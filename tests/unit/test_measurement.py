import json

import pytest

from bench.baselines import combine, summarize_llama
from bench.generate import fixed_prompt, same_tokens, summarize_runs
from bench.manifest import Measurement, measure, run_manifest, summarize, write_run
from tools import inspect_host


class ManualClock:
    def __init__(self):
        self.now_ns = 0

    def __call__(self):
        return self.now_ns


def test_samples_exclude_warmup_and_time_between_operations():
    clock = ManualClock()
    service_times_ns = iter([900, 900, 100, 300, 200])

    def operation():
        clock.now_ns += next(service_times_ns)

    def clock_with_queueing():
        reading = clock.now_ns
        if clock_with_queueing.stopping:
            clock.now_ns += 5000
        clock_with_queueing.stopping = not clock_with_queueing.stopping
        return reading

    clock_with_queueing.stopping = False
    assert measure(operation, warmups=2, repeats=3, clock_ns=clock_with_queueing) == (
        100,
        300,
        200,
    )


def test_empty_operation_on_a_stopped_clock_is_rejected():
    durations_ns = measure(lambda: None, warmups=0, repeats=2, clock_ns=ManualClock())
    with pytest.raises(ValueError, match="nonpositive"):
        Measurement("empty", {}, durations_ns, logical_bytes=0)


def test_measurement_without_samples_is_rejected():
    with pytest.raises(ValueError, match="no samples"):
        Measurement("empty", {}, (), logical_bytes=0)


def test_summary_rates_follow_from_the_samples():
    summary = summarize(
        Measurement("copy", {}, (100, 200, 400), 1000, floating_point_operations=600)
    )
    assert summary["median_ns"] == 200
    assert summary["gigabytes_per_second"] == 5.0
    assert summary["gigaflops_per_second"] == 3.0
    assert summary["durations_ns"] == [100, 200, 400]


def test_completed_run_is_never_overwritten(tmp_path):
    path = tmp_path / "run.json"
    write_run(path, {"python": "3.11"}, [Measurement("copy", {}, (10,), 80)])
    original = path.read_bytes()
    assert json.loads(original)["measurements"][0]["gigabytes_per_second"] == 8.0
    with pytest.raises(FileExistsError):
        write_run(path, {}, [])
    assert path.read_bytes() == original


def test_generation_rates_follow_from_token_times():
    runs = [
        {"censored": False, "token_ns": [100_000_000, 120_000_000, 140_000_000]},
        {"censored": False, "token_ns": [200_000_000, 210_000_000, 220_000_000]},
        {"censored": False, "token_ns": [200_000_000, 240_000_000, 280_000_000]},
        {"censored": True, "token_ns": [900_000_000]},
    ]
    assert summarize_runs(50, runs) == {
        "completed_runs": 3,
        "first_token_milliseconds": 200,
        "prefill_tokens_per_second": 250,
        "decode_milliseconds_per_token": 20,
        "decode_tokens_per_second": 50,
    }


def test_single_token_runs_report_no_decode_rate():
    summary = summarize_runs(8, [{"censored": False, "token_ns": [1_000_000]}])
    assert "decode_tokens_per_second" not in summary
    assert summarize_runs(8, [{"censored": True, "token_ns": []}]) == {"completed_runs": 0}
    with pytest.raises(ValueError, match="positive"):
        summarize_runs(8, [{"censored": False, "token_ns": []}])


def test_timed_out_runs_are_compared_over_their_common_tokens():
    assert same_tokens([1, 2, 3], [1, 2])
    assert same_tokens([1, 2], [1, 2, 3])
    assert not same_tokens([1, 2, 3], [1, 4])


def test_fixed_prompt_has_the_requested_length():
    class WordCodec:
        def encode(self, text):
            return list(range(7))

    assert fixed_prompt(WordCodec(), 5) == [0, 1, 2, 3, 4]
    assert fixed_prompt(WordCodec(), 14) == [*range(7), *range(7)]
    assert len(fixed_prompt(WordCodec(), 100)) == 100


def test_llama_summary_uses_its_fastest_batch_size():
    prompt = [
        {"samples_ns": [300, 500, 400], "n_ubatch": 512, "build_commit": "abc"},
        {"samples_ns": [100, 900, 200], "n_ubatch": 2048, "build_commit": "abc"},
    ]
    result = summarize_llama(prompt, [{"samples_ns": [40, 80, 60]}], length=20, tokens=10)
    assert result["batch"] == 2048
    assert result["summary"]["first_token_milliseconds"] == 200 / 1e6
    assert result["summary"]["prefill_tokens_per_second"] == 1e8
    assert result["summary"]["decode_milliseconds_per_token"] == 6 / 1e6


def test_rounds_are_combined_by_their_median():
    rounds = [
        {"summary": {"first_token_milliseconds": first, "decode_milliseconds_per_token": decode}}
        for first, decode in ((3, 9), (1, 7), (2, 8))
    ]
    combined = combine(rounds)
    assert combined["first_token_milliseconds"] == {"median": 2, "rounds": [3, 1, 2]}
    assert combined["decode_milliseconds_per_token"]["median"] == 8


def test_run_record_works_where_host_tools_are_missing(monkeypatch):
    monkeypatch.setattr(inspect_host, "run", lambda *arguments, **options: None)
    host = run_manifest()["host"]
    assert host["memory_bytes"] is None
    assert host["page_bytes"] is None
    json.dumps(host)
