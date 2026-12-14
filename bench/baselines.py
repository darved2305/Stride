import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from bench.generate import fixed_prompt, same_tokens, summarize_runs
from bench.manifest import run_manifest
from stride.manifest import verify_snapshot
from stride.text import TextCodec
from tools.inspect_host import sysctl

STRIDE_BACKENDS = {"float16": "metal", "int8": "metal-int8"}
LLAMA_BATCHES = (512, 2048)


def run_json(command: list[str]) -> object:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.strip()[-2000:]}")
    return json.loads(result.stdout)


def run_stride(arguments: argparse.Namespace, precision: str, length: int) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "run.json"
        command = [
            sys.executable,
            "-m",
            "bench.generate",
            "--manifest",
            str(arguments.manifest),
            "--backend",
            STRIDE_BACKENDS[precision],
            "--input-length",
            str(length),
            "--output-length",
            str(arguments.output_tokens),
            "--runs",
            str(arguments.runs),
            "--out",
            str(path),
        ]
        subprocess.run(command, capture_output=True, text=True, check=True)
        record = json.loads(path.read_text(encoding="utf-8"))
    return {"version": record["source"]["commit"], "runs": record["runs"]}


def run_mlx(arguments: argparse.Namespace, precision: str, prompt: Path) -> dict:
    return run_json(
        [
            str(arguments.mlx_python),
            str(Path(__file__).with_name("mlx_worker.py")),
            "--model",
            str(arguments.manifest.parent),
            "--precision",
            precision,
            "--prompt",
            str(prompt),
            "--output-tokens",
            str(arguments.output_tokens),
            "--runs",
            str(arguments.runs),
        ]
    )


def summarize_llama(prompt: list[dict], decode: list[dict], length: int, tokens: int) -> dict:
    fastest = min(prompt, key=lambda entry: statistics.median(entry["samples_ns"]))
    prompt_ns = statistics.median(fastest["samples_ns"])
    decode_ns = statistics.median(decode[0]["samples_ns"]) / tokens
    return {
        "version": f"llama.cpp {fastest['build_commit']}",
        "batch": fastest["n_ubatch"],
        "summary": {
            "completed_runs": len(fastest["samples_ns"]),
            "first_token_milliseconds": prompt_ns / 1e6,
            "prefill_tokens_per_second": length * 1e9 / prompt_ns,
            "decode_milliseconds_per_token": decode_ns / 1e6,
            "decode_tokens_per_second": 1e9 / decode_ns,
        },
    }


def run_llama(arguments: argparse.Namespace, precision: str, length: int) -> dict:
    model = arguments.llama_int8 if precision == "int8" else arguments.llama_float16
    shared = [
        str(arguments.llama_bench),
        "--model",
        str(model),
        "--output",
        "json",
        "--repetitions",
        str(arguments.runs),
        "--offline",
    ]
    prompt = run_json(
        [
            *shared,
            "--n-prompt",
            str(length),
            "--n-gen",
            "0",
            "--ubatch-size",
            ",".join(map(str, LLAMA_BATCHES)),
        ]
    )
    tokens = arguments.output_tokens
    decode = run_json(
        [*shared, "--n-prompt", "0", "--n-gen", str(tokens), "--n-depth", str(length)]
    )
    return summarize_llama(prompt, decode, length, tokens)


def combine(rounds: list[dict]) -> dict:
    metrics = ("first_token_milliseconds", "decode_milliseconds_per_token")
    return {
        name: {
            "median": statistics.median(entry["summary"][name] for entry in rounds),
            "rounds": [entry["summary"][name] for entry in rounds],
        }
        for name in metrics
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--precision", choices=STRIDE_BACKENDS, required=True)
    parser.add_argument("--input-length", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--rest-seconds", type=float, default=2)
    parser.add_argument("--mlx-python", type=Path)
    parser.add_argument("--llama-bench", type=Path)
    parser.add_argument("--llama-float16", type=Path)
    parser.add_argument("--llama-int8", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if min(arguments.input_length, arguments.runs, arguments.rounds) < 1:
        parser.error("input length, runs and rounds must be positive")
    if arguments.output_tokens < 2 or arguments.rest_seconds < 0:
        parser.error("at least two output tokens and a nonnegative rest are needed")
    if arguments.llama_bench and not getattr(arguments, f"llama_{arguments.precision}"):
        parser.error(f"llama.cpp needs --llama-{arguments.precision}")
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")

    codec = TextCodec(verify_snapshot(arguments.manifest))
    length = arguments.input_length
    record = run_manifest() | {
        "precision": arguments.precision,
        "input_tokens": length,
        "output_tokens": arguments.output_tokens,
        "engines": {},
    }
    with tempfile.TemporaryDirectory() as directory:
        prompt = Path(directory) / "prompt.json"
        prompt.write_text(json.dumps(fixed_prompt(codec, length)), encoding="utf-8")
        engines: dict[str, Callable[[], dict]] = {
            "stride": lambda: run_stride(arguments, arguments.precision, length)
        }
        if arguments.mlx_python:
            engines["mlx-lm"] = lambda: run_mlx(arguments, arguments.precision, prompt)
        if arguments.llama_bench:
            engines["llama.cpp"] = lambda: run_llama(arguments, arguments.precision, length)
        rounds: dict[str, list[dict]] = {name: [] for name in engines}
        for index in range(arguments.rounds):
            for name in engines if index % 2 == 0 else reversed(engines):
                result = engines[name]()
                if "runs" in result:
                    result["summary"] = summarize_runs(length, result["runs"])
                rounds[name].append(result)
                time.sleep(arguments.rest_seconds)
    for name, results in rounds.items():
        record["engines"][name] = {"combined": combine(results), "rounds": results}
    if "mlx-lm" in rounds:
        pairs = zip(rounds["stride"], rounds["mlx-lm"], strict=True)
        record["same_tokens_as_mlx"] = all(
            same_tokens(first["runs"][0]["generated_ids"], second["runs"][0]["generated_ids"])
            for first, second in pairs
        )
    record["swap_at_end"] = sysctl("vm.swapusage")
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    for name, engine in record["engines"].items():
        combined = engine["combined"]
        print(
            f"{name:10s} first token {combined['first_token_milliseconds']['median']:7.1f} ms  "
            f"decode {combined['decode_milliseconds_per_token']['median']:6.2f} ms/token"
        )


if __name__ == "__main__":
    main()
