import json

import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models

from stride.generation import RequestError, generate, validate_request
from stride.runtime import NumpyBackend
from stride.sampling import SamplingSettings
from stride.text import (
    TextCodec,
    TextError,
    TextStream,
    byte_level_alphabet,
    read_default_system,
)

PROMPT = [5, 61, 0, 17]


@pytest.fixture(scope="module")
def codec(tmp_path_factory):
    pieces = {byte: piece for piece, byte in byte_level_alphabet().items()}
    content = [*range(0x20, 0x5B), *"é€👍".encode(), 0xFF]
    vocabulary = {pieces[byte]: index for index, byte in enumerate(dict.fromkeys(content))}
    tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken("<|end|>", special=True)])
    tokenizer.add_tokens(["<tool>"])
    directory = tmp_path_factory.mktemp("tokenizer")
    tokenizer.save(str(directory / "tokenizer.json"))
    template = r"{{- '<|im_start|>system\nBe brief.<|im_end|>\n' }}"
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    return TextCodec(directory)


def ids_for(codec, content):
    ids = {codec.token_bytes(token): token for token in range(len(codec._tokenizer.get_vocab()))}
    return [ids[bytes([byte])] for byte in content]


def stream_text(codec, ids, stops=()):
    stream = TextStream(codec, stops)
    deltas = []
    for token in ids:
        deltas.append(stream.push(token))
        if stream.stopped:
            break
    return [*deltas, stream.finish()]


def test_split_characters_are_held_until_complete(codec):
    ids = ids_for(codec, "A€👍".encode())
    assert stream_text(codec, ids) == ["A", "", "", "€", "", "", "", "👍", ""]


def test_incomplete_character_is_dropped_at_the_end(codec):
    ids = ids_for(codec, "OK👍".encode()[:-1])
    assert "".join(stream_text(codec, ids)) == "OK"


def test_invalid_bytes_match_the_tokenizer_decoder(codec):
    ids = ids_for(codec, b"A\xffB")
    assert "".join(stream_text(codec, ids)) == codec._tokenizer.decode(ids) == "A�B"


def test_special_tokens_are_hidden_and_other_added_tokens_are_shown(codec):
    special, added = codec.encode("<|end|><tool>")
    assert codec.token_bytes(special) == b""
    assert codec.token_bytes(added) == b"<tool>"


@pytest.mark.parametrize(
    ("text", "stops", "expected"),
    [
        ("HELLO END NOW", ("END",), "HELLO "),
        ("HELLO EN", ("END",), "HELLO EN"),
        ("ABABC", ("ABC",), "AB"),
        ("ABCD", ("BC", "ABCD"), "A"),
        ("XAB", ("B", "AB"), "X"),
        ("A€B", ("€",), "A"),
    ],
)
def test_stop_strings_across_token_boundaries(codec, text, stops, expected):
    assert "".join(stream_text(codec, ids_for(codec, text.encode()), stops)) == expected


def test_possible_stop_prefix_is_never_emitted_early(codec):
    deltas = stream_text(codec, ids_for(codec, b"AENDB"), ("END",))
    assert deltas == ["A", "", "", "", ""]


def test_unmapped_token_and_empty_stop_are_rejected(codec):
    with pytest.raises(TextError, match="no text mapping"):
        codec.token_bytes(10_000)
    with pytest.raises(TextError, match="empty"):
        TextStream(codec, ("",))


@pytest.mark.parametrize(
    "messages",
    [
        None,
        [],
        ["hello"],
        [{"role": "user"}],
        [{"role": "user", "content": 5}],
        [{"role": "user", "content": "A", "name": "B"}],
        [{"role": "assistant", "content": "A"}],
        [{"role": "system", "content": "A"}],
        [{"role": "user", "content": "A"}, {"role": "user", "content": "B"}],
        [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}],
        [{"role": "user", "content": "A"}, {"role": "system", "content": "B"}],
        [{"role": "tool", "content": "A"}],
        [{"role": "user", "content": "A<|end|>"}],
    ],
)
def test_invalid_chat_is_rejected(codec, messages):
    with pytest.raises(TextError):
        codec.render_chat(messages)


def collect(toy_spec, toy_weights, codec, max_new_tokens=12, stops=(), use_cache=True, **sampling):
    return list(
        generate(
            toy_spec,
            NumpyBackend(toy_spec, toy_weights),
            PROMPT,
            max_new_tokens,
            SamplingSettings(**sampling),
            TextStream(codec, stops),
            toy_spec.max_positions,
            use_cache,
        )
    )


@pytest.mark.parametrize("sampling", [{}, {"temperature": 1.0, "seed": 4, "top_p": 0.9}])
def test_cached_and_uncached_generation_agree(toy_spec, toy_weights, codec, sampling):
    cached = collect(toy_spec, toy_weights, codec, **sampling)
    assert cached == collect(toy_spec, toy_weights, codec, use_cache=False, **sampling)
    assert cached == collect(toy_spec, toy_weights, codec, **sampling)


@pytest.mark.parametrize("temperature", [0.0, 2.0])
def test_rows_without_a_token_are_never_chosen(
    toy_spec, toy_weights, codec, monkeypatch, temperature
):
    def prefer_padding_rows(*arguments):
        logits = np.zeros(codec.mapped_tokens + 5, np.float32)
        logits[codec.mapped_tokens :] = 50
        return logits

    monkeypatch.setattr(NumpyBackend, "forward", prefer_padding_rows)
    events = collect(toy_spec, toy_weights, codec, temperature=temperature)
    assert events
    assert all(event.token < codec.mapped_tokens for event in events)


def test_length_limit_ends_generation(toy_spec, toy_weights, codec):
    events = collect(toy_spec, toy_weights, codec, max_new_tokens=3)
    assert [event.finish_reason for event in events] == [None, None, "length"]


def test_stop_token_is_reported_once_and_last(toy_spec, toy_weights, codec, monkeypatch):
    tokens = iter([1, 2, 63, 4])
    monkeypatch.setattr("stride.generation.choose_token", lambda *arguments: next(tokens))
    monkeypatch.setattr(codec, "token_bytes", lambda token: b"" if token == 63 else b"A")
    events = collect(toy_spec, toy_weights, codec)
    assert [event.token for event in events] == [1, 2, 63]
    assert [event.finish_reason for event in events] == [None, None, "stop"]
    assert "".join(event.text for event in events) == "AA"


def test_held_text_is_released_at_the_length_limit(toy_spec, toy_weights, codec, monkeypatch):
    tokens = iter(ids_for(codec, b"ABE"))
    monkeypatch.setattr("stride.generation.choose_token", lambda *arguments: next(tokens))
    events = collect(toy_spec, toy_weights, codec, max_new_tokens=3, stops=("END",))
    assert "".join(event.text for event in events) == "ABE"
    assert events[-1].finish_reason == "length"


def test_stop_string_ends_generation(toy_spec, toy_weights, codec, monkeypatch):
    tokens = iter(ids_for(codec, b"ABCDE"))
    monkeypatch.setattr("stride.generation.choose_token", lambda *arguments: next(tokens))
    events = collect(toy_spec, toy_weights, codec, stops=("CD",))
    assert "".join(event.text for event in events) == "AB"
    assert events[-1].finish_reason == "stop"
    assert len(events) == 4


@pytest.mark.parametrize(
    ("prompt", "max_new_tokens"), [([], 1), ([1], 0), ([1] * 60, 5), ([64], 1), ([-1], 1)]
)
def test_invalid_request_is_rejected(toy_spec, toy_weights, codec, prompt, max_new_tokens):
    with pytest.raises(RequestError):
        next(
            generate(
                toy_spec,
                NumpyBackend(toy_spec, toy_weights),
                prompt,
                max_new_tokens,
                SamplingSettings(),
                TextStream(codec),
                toy_spec.max_positions,
            )
        )


def test_default_system_message_comes_from_the_template(codec):
    rendered = codec.render_chat([{"role": "user", "content": "A"}])
    assert rendered.startswith("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nA")


@pytest.mark.parametrize("template", ["", "no default", "<|im_start|>system\\nA<|im_end|>\\n" * 2])
def test_template_without_one_default_system_message_is_rejected(tmp_path, template):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    with pytest.raises(TextError, match="default system"):
        read_default_system(tmp_path)


def test_sequence_limit_is_configurable(toy_spec):
    validate_request(toy_spec, [1] * 10, 10, 20)
    with pytest.raises(RequestError, match="19-token limit"):
        validate_request(toy_spec, [1] * 10, 10, 19)
    with pytest.raises(RequestError, match="64-token limit"):
        validate_request(toy_spec, [1] * 60, 5, 1000)
