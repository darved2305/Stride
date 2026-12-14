import json
import shlex
import signal
import subprocess
import sys

import pytest

from stride import _native


def command(manifest_path, *arguments):
    return [sys.executable, "-m", "stride.cli", "--manifest", str(manifest_path), *arguments]


def run(manifest_path, *arguments, stdin=b""):
    return subprocess.run(
        command(manifest_path, *arguments),
        input=stdin,
        capture_output=True,
        timeout=120,
        check=False,
    )


def test_raw_prompt_from_standard_input(manifest_path, oracle_directory, tmp_path):
    index = json.loads((oracle_directory / "index.json").read_text(encoding="utf-8"))
    text = json.loads((oracle_directory / "text.json").read_text(encoding="utf-8"))
    timing_path = tmp_path / "timing.json"
    result = run(
        manifest_path,
        *("--prompt", "-", "--max-tokens", "24", "--show-ids"),
        *("--timing-json", str(timing_path)),
        stdin=text["texts"]["mixed_scripts"]["text"].encode(),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.decode() == index["cases"]["mixed_scripts"]["generated_text"]
    assert json.loads(result.stderr)["prompt"] == text["texts"]["mixed_scripts"]["ids"]
    timing = json.loads(timing_path.read_text())
    assert timing["generated_tokens"] == len(timing["token_seconds"]) == 24
    assert timing["token_seconds"] == sorted(timing["token_seconds"])


def test_chat_file(manifest_path, oracle_directory, tmp_path):
    index = json.loads((oracle_directory / "index.json").read_text(encoding="utf-8"))
    text = json.loads((oracle_directory / "text.json").read_text(encoding="utf-8"))
    chat_path = tmp_path / "chat.json"
    chat_path.write_text(json.dumps(text["chats"]["chat_multi_turn"]["messages"]))
    for options in ([], ["--no-cache"], ["--backend", "numpy"], ["--backend", "cpu-scalar"]):
        result = run(manifest_path, "--chat", str(chat_path), *options)
        assert result.returncode == 0, result.stderr
        assert result.stdout.decode() == index["cases"]["chat_multi_turn"]["generated_text"]


def test_same_seed_repeats_a_sampled_answer(manifest_path):
    arguments = ("--prompt", "Once upon a time", "--max-tokens", "12", "--temperature", "1")
    first, second = (run(manifest_path, *arguments, "--seed", "7") for _ in range(2))
    other = run(manifest_path, *arguments, "--seed", "8")
    assert first.returncode == other.returncode == 0
    assert first.stdout == second.stdout != other.stdout


@pytest.mark.parametrize(
    ("arguments", "stdin"),
    [
        (("--prompt", ""), b""),
        (("--prompt", "A", "--max-tokens", "0"), b""),
        (("--prompt", "A", "--max-tokens", "2048"), b""),
        (("--prompt", "A", "--temperature", "3"), b""),
        (("--prompt", "A", "--stop", ""), b""),
        (("--prompt", "-"), b"\xff"),
        (("--chat", "-"), b"{"),
        (("--chat", "-"), b'[{"role": "assistant", "content": "A"}]'),
        (("--chat", "missing.json"), b""),
        (("--chat", "-"), b"[" * 200_000),
        (("--chat", "-"), b"9" * 10_000),
        (("--chat", "-"), b'[{"role": "user", "content": "\\ud800"}]'),
        (("--prompt", "-"), b"a b " * 100_000),
        (("--prompt", b"\xff"), b""),
        (("--prompt", "A", "--timing-json", "missing/timing.json"), b""),
    ],
)
def test_invalid_input_exits_with_two(manifest_path, arguments, stdin):
    result = run(manifest_path, *arguments, stdin=stdin)
    assert result.returncode == 2
    assert result.stdout == b""
    assert result.stderr.startswith(b"invalid input:")


def test_model_failure_exits_with_three(tmp_path):
    result = run(tmp_path / "manifest.json", "--prompt", "A")
    assert result.returncode == 3
    assert result.stderr.startswith(b"model failure:")


def test_interrupt_exits_cleanly(manifest_path):
    with subprocess.Popen(
        command(manifest_path, "--prompt", "Once upon a time", "--max-tokens", "2000"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        assert process.stdout.read(1)
        process.send_signal(signal.SIGINT)
        _, errors = process.communicate(timeout=30)
    assert process.returncode == 130
    assert errors == b"interrupted\n"


@pytest.mark.parametrize("redirection", ["--prompt - <&-", "--prompt A >&-"])
def test_closed_standard_stream_is_reported(manifest_path, redirection):
    line = shlex.join(command(manifest_path)) + " " + redirection
    result = subprocess.run(line, shell=True, capture_output=True, timeout=120, check=False)
    assert result.returncode == 2
    assert result.stderr.startswith(b"invalid input:")


def test_closed_pipe_ends_quietly(manifest_path):
    with subprocess.Popen(
        command(manifest_path, "--prompt", "Once upon a time", "--max-tokens", "2000"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        assert process.stdout.read(1)
        process.stdout.close()
        errors = process.stderr.read()
        process.wait(timeout=30)
    assert process.returncode == 141
    assert errors == b""


@pytest.mark.parametrize("backend", ["metal", "metal-int8"])
@pytest.mark.parametrize("sampling", [(), ("--temperature", "0.7", "--top-p", "0.8")])
def test_speculation_prints_the_same_answer(manifest_path, backend, sampling):
    if not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    prompt = "Repeat: the red fox, the red fox, the red fox, the red"
    arguments = ("--backend", backend, "--prompt", prompt, "--max-tokens", "60", *sampling)
    plain, speculative = (
        run(manifest_path, *arguments, *extra) for extra in ((), ("--speculate",))
    )
    assert plain.returncode == speculative.returncode == 0, speculative.stderr
    assert plain.stdout == speculative.stdout


def test_speculation_without_the_cache_is_invalid(manifest_path):
    result = run(manifest_path, "--prompt", "A", "--speculate", "--no-cache")
    assert result.returncode == 2
