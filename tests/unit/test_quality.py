import json

import numpy as np
import pytest

from bench.quality import (
    TokenScores,
    bootstrap_means,
    compare_rows,
    failed_limits,
    length_slices,
    read_text,
    score_text,
    summarize_scores,
    summarize_task,
)
from bench.tasks import (
    CODE_CONTEXT_LINES,
    GRADERS,
    RECORD_COUNTS,
    Item,
    code_items,
    extraction_items,
    retrieval_items,
)
from stride.reference.model import score
from stride.runtime import NumpyBackend


def make_scores(reference_loss, candidate_loss, agreement, block, position=None) -> TokenScores:
    rows = len(reference_loss)
    return TokenScores(
        position=np.arange(rows) if position is None else np.asarray(position),
        block=np.asarray(block),
        reference_loss=np.asarray(reference_loss, dtype=np.float64),
        candidate_loss=np.asarray(candidate_loss, dtype=np.float64),
        divergence=np.zeros(rows),
        agreement=np.asarray(agreement),
        relative_error=np.zeros(rows),
    )


def test_row_comparison_matches_a_hand_computed_case():
    reference = np.log(np.array([[0.5, 0.25, 0.25]], dtype=np.float32)) + 3
    candidate = np.log(np.array([[0.25, 0.625, 0.125]], dtype=np.float32)) - 2
    result = compare_rows(reference, candidate, np.array([0]))
    assert result["reference_loss"][0] == pytest.approx(np.log(2), abs=1e-6)
    assert result["candidate_loss"][0] == pytest.approx(np.log(4), abs=1e-6)
    assert result["divergence"][0] == pytest.approx(
        0.5 * np.log(2) + 0.25 * np.log(0.4) + 0.25 * np.log(2), abs=1e-6
    )
    assert not result["agreement"][0]


def test_relative_error_is_measured_against_the_reference():
    reference = np.array([[3.0, 4.0]], dtype=np.float32)
    candidate = np.array([[3.0, 4.5]], dtype=np.float32)
    result = compare_rows(reference, candidate, np.array([0]))
    assert result["relative_error"][0] == pytest.approx(0.1)


def test_nonfinite_logits_are_rejected():
    good = np.zeros((1, 3), dtype=np.float32)
    bad = np.array([[0, np.nan, 0]], dtype=np.float32)
    with pytest.raises(FloatingPointError):
        compare_rows(good, bad, np.array([0]))


def test_text_scores_match_one_pass_over_each_window(toy_spec, toy_weights, monkeypatch):
    monkeypatch.setattr("bench.quality.ROWS_PER_STEP", 3)
    ids = np.random.default_rng(1).integers(0, toy_spec.vocabulary_rows, 19)
    backend = NumpyBackend(toy_spec, toy_weights)
    scores = score_text(backend, backend, ids, 8)
    losses = []
    for window in (ids[:8], ids[8:16], ids[16:]):
        logits = score(toy_spec, toy_weights, window[:-1], len(window) - 1).astype(np.float64)
        normalizer = np.log(np.exp(logits).sum(axis=1))
        losses += list(normalizer - logits[np.arange(len(window) - 1), window[1:]])
    np.testing.assert_allclose(scores.reference_loss, losses, rtol=1e-5)
    np.testing.assert_array_equal(scores.candidate_loss, scores.reference_loss)
    assert scores.position.tolist() == [*range(7), *range(7), 0, 1]
    assert scores.block.tolist() == [0, 0, 0, 1, 1, 1, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6]
    assert scores.agreement.all()
    assert not scores.divergence.any()


def test_bootstrap_resamples_whole_blocks():
    values = np.array([0.0] * 50 + [1.0] * 50)
    means = bootstrap_means(values, np.repeat([3, 9], 50))
    assert set(np.unique(means)) == {0.0, 0.5, 1.0}
    assert np.mean(means == 0.5) == pytest.approx(0.5, abs=0.03)


def test_summary_reports_relative_perplexity_and_agreement():
    summary = summarize_scores(
        make_scores([1, 2, 3, 2], [1.1, 2.1, 3.1, 2.1], [True, True, True, False], [0, 0, 1, 1])
    )
    assert summary["reference_perplexity"] == pytest.approx(np.exp(2))
    assert summary["perplexity_increase_percent"] == pytest.approx(100 * (np.exp(0.1) - 1))
    assert summary["perplexity_increase_interval"] == pytest.approx([100 * (np.exp(0.1) - 1)] * 2)
    assert summary["agreement_percent"] == 75
    assert summary["agreement_interval"] == [50, 100]


def test_length_slices_cover_every_token_once():
    position = np.tile(np.arange(1000), 2)
    rows = len(position)
    scores = make_scores(np.ones(rows), np.ones(rows), np.ones(rows, bool), position, position)
    slices = dict(length_slices(scores, 1000))
    assert list(slices) == ["0-128", "128-256", "256-512", "512-1000"]
    assert [part["tokens"] for part in slices.values()] == [256, 256, 512, 976]


def test_retrieval_targets_are_unique_and_spread_through_the_context():
    items = retrieval_items(90, seed=4)
    assert len(items) == 90
    for records in RECORD_COUNTS:
        depths = []
        for item in (item for item in items if item.group == f"{records} records"):
            listing, question = item.prompt.split("\n\n")
            lines = listing.splitlines()
            name = question.removeprefix("What is the code for ").split("?")[0]
            matches = [index for index, line in enumerate(lines) if f" {name} is " in line]
            assert len(lines) == records
            assert len(matches) == 1
            assert lines[matches[0]] == f"The code for {name} is {item.expected}."
            assert listing.count(item.expected) == 1
            depths.append(matches[0] / records)
        counts, _ = np.histogram(depths, bins=5, range=(0, 1))
        assert counts.min() >= len(depths) // 5 - 2


def test_tasks_depend_only_on_the_seed():
    assert retrieval_items(9, 1) == retrieval_items(9, 1) != retrieval_items(9, 2)
    assert extraction_items(9, 1) == extraction_items(9, 1) != extraction_items(9, 2)


def test_extraction_answers_appear_in_the_sentence():
    for item in extraction_items(40, seed=0):
        sentence = item.prompt.split("\n\n")[0]
        fields = json.loads(item.expected)
        assert set(fields) == {"person", "quantity", "item", "city"}
        assert all(str(value) in sentence for value in fields.values())


def test_code_prompts_and_answers_rebuild_the_source():
    lines = [f"    value_{index} = compute({index})" for index in range(CODE_CONTEXT_LINES + 30)]
    source = "\n".join(lines)
    items = code_items(source, 30)
    assert len({item.prompt for item in items}) == 30
    for item in items:
        assert item.prompt + item.expected in source
        assert item.expected
    with pytest.raises(ValueError, match="usable lines"):
        code_items(source, 31)


@pytest.mark.parametrize(
    ("task", "text", "expected", "correct"),
    [
        ("retrieval", " 12345.", "12345", True),
        ("retrieval", "112345", "12345", False),
        ("extraction", '```json\n{"b": 2, "a": "x"}\n```', '{"a": "x", "b": 2}', True),
        ("extraction", '{"a": "x", "b": "2"}', '{"a": "x", "b": 2}', False),
        ("extraction", "a is x", '{"a": "x"}', False),
        ("code", "foo(1) ", "foo(1)", True),
        ("code", "foo(1)", "foo(2)", False),
    ],
)
def test_graders(task, text, expected, correct):
    assert GRADERS[task](text, expected) is correct


def test_task_summary_compares_the_same_items():
    items = [Item("", False, "1", group, (), 1) for group in ("a", "a", "b", "b")]
    summary = summarize_task(items, [("1", "1"), ("1", "2"), ("3", "1"), ("1", "4")], "code")
    assert summary["reference_percent"] == 75
    assert summary["candidate_percent"] == 50
    assert summary["change_points"] == -25
    assert summary["same_answer_percent"] == 25
    assert summary["groups"] == {"a": [2, 100, 50], "b": [2, 50, 50]}


@pytest.mark.parametrize(
    ("increase", "agreement", "change", "failures"),
    [
        (3.0, 95.0, -2.0, []),
        (3.1, 95.0, 0.0, ["prose: perplexity"]),
        (0.0, 94.9, 0.0, ["prose: agreement"]),
        (0.0, 100.0, -2.1, ["retrieval: task score"]),
    ],
)
def test_limits(increase, agreement, change, failures):
    text = {"perplexity_increase_percent": increase, "agreement_percent": agreement}
    assert failed_limits({"prose": text}, {"retrieval": {"change_points": change}}) == failures


def test_short_text_is_rejected(tmp_path):
    class ByteCodec:
        def encode(self, text):
            return list(text.encode())

    path = tmp_path / "text.txt"
    path.write_text("abcdef")
    ids, source = read_text(ByteCodec(), path, 2, 4)
    assert bytes(ids.tolist()) == b"cdef"
    assert source["skipped_tokens"] == 2
    with pytest.raises(ValueError, match="too few tokens"):
        read_text(ByteCodec(), path, 3, 4)
