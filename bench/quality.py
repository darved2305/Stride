import argparse
import dataclasses
import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.manifest import run_manifest
from bench.tasks import GRADERS, Item, code_items, extraction_items, retrieval_items
from stride.config import ModelSpec, load_spec
from stride.generation import generate
from stride.manifest import WEIGHTS_NAME, verify_snapshot
from stride.runtime import BACKENDS, Backend, open_backend, read_weights
from stride.sampling import SamplingSettings
from stride.settings import RuntimeSettings, load_settings
from stride.text import TextCodec, TextStream
from tools.inspect_host import sysctl

ROWS_PER_STEP = 128
ROWS_PER_COMPARISON = 16
BOOTSTRAP_DRAWS = 5000
PERPLEXITY_LIMIT_PERCENT = 3.0
AGREEMENT_LIMIT_PERCENT = 95.0
TASK_DROP_LIMIT_POINTS = 2.0


@dataclass(frozen=True)
class TokenScores:
    position: np.ndarray
    block: np.ndarray
    reference_loss: np.ndarray
    candidate_loss: np.ndarray
    divergence: np.ndarray
    agreement: np.ndarray
    relative_error: np.ndarray


def log_probabilities(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64)
    shifted -= shifted.max(axis=-1, keepdims=True)
    shifted -= np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return shifted


def compare_rows(reference: np.ndarray, candidate: np.ndarray, labels: np.ndarray) -> dict:
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise FloatingPointError("logits are not finite")
    rows = np.arange(len(labels))
    expected, actual = log_probabilities(reference), log_probabilities(candidate)
    error = candidate.astype(np.float64) - reference
    return {
        "reference_loss": -expected[rows, labels],
        "candidate_loss": -actual[rows, labels],
        "divergence": (np.exp(expected) * (expected - actual)).sum(axis=-1),
        "agreement": reference.argmax(axis=-1) == candidate.argmax(axis=-1),
        "relative_error": np.sqrt(
            np.square(error).mean(axis=-1) / np.square(reference, dtype=np.float64).mean(axis=-1)
        ),
    }


def score_text(
    reference: Backend, candidate: Backend, ids: np.ndarray, window_tokens: int
) -> TokenScores:
    columns = {field.name: [] for field in dataclasses.fields(TokenScores)}
    block = 0
    for window_start in range(0, len(ids), window_tokens):
        window = ids[window_start : window_start + window_tokens]
        caches = [backend.create_cache(len(window)) for backend in (reference, candidate)]
        for start in range(0, len(window) - 1, ROWS_PER_STEP):
            inputs = window[start : min(start + ROWS_PER_STEP, len(window) - 1)]
            labels = window[start + 1 : start + 1 + len(inputs)]
            logits = [
                backend.score(inputs, cache, len(inputs))
                for backend, cache in zip((reference, candidate), caches, strict=True)
            ]
            for row in range(0, len(inputs), ROWS_PER_COMPARISON):
                rows = slice(row, row + ROWS_PER_COMPARISON)
                compared = compare_rows(logits[0][rows], logits[1][rows], labels[rows])
                for name, values in compared.items():
                    columns[name].append(values)
            columns["position"].append(np.arange(start, start + len(inputs)))
            columns["block"].append(np.full(len(inputs), block))
            block += 1
    return TokenScores(**{name: np.concatenate(values) for name, values in columns.items()})


def bootstrap_means(values: np.ndarray, blocks: np.ndarray, seed: int = 0) -> np.ndarray:
    _, index = np.unique(blocks, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=values)
    draws = np.random.default_rng(seed).integers(
        0, len(counts), size=(BOOTSTRAP_DRAWS, len(counts))
    )
    return sums[draws].sum(axis=1) / counts[draws].sum(axis=1)


def interval(means: np.ndarray) -> list[float]:
    return [float(bound) for bound in np.percentile(means, [2.5, 97.5])]


def summarize_scores(scores: TokenScores) -> dict:
    added_loss = scores.candidate_loss - scores.reference_loss
    agreement = scores.agreement.astype(np.float64)
    increase = 100 * np.expm1(bootstrap_means(added_loss, scores.block))
    return {
        "tokens": len(added_loss),
        "blocks": len(np.unique(scores.block)),
        "reference_perplexity": math.exp(scores.reference_loss.mean()),
        "candidate_perplexity": math.exp(scores.candidate_loss.mean()),
        "perplexity_increase_percent": 100 * math.expm1(added_loss.mean()),
        "perplexity_increase_interval": interval(increase),
        "agreement_percent": 100 * float(agreement.mean()),
        "agreement_interval": interval(100 * bootstrap_means(agreement, scores.block)),
        "mean_divergence_nats": float(scores.divergence.mean()),
        "largest_divergence_nats": float(scores.divergence.max()),
        "mean_relative_error": float(scores.relative_error.mean()),
    }


def select(scores: TokenScores, chosen: np.ndarray) -> TokenScores:
    return TokenScores(
        **{
            field.name: getattr(scores, field.name)[chosen]
            for field in dataclasses.fields(TokenScores)
        }
    )


def length_slices(scores: TokenScores, window_tokens: int) -> Iterator[tuple[str, dict]]:
    start, end = 0, ROWS_PER_STEP
    while start < window_tokens:
        chosen = (scores.position >= start) & (scores.position < end)
        if chosen.any():
            yield f"{start}-{min(end, window_tokens)}", summarize_scores(select(scores, chosen))
        start, end = end, end * 2


def answer(
    spec: ModelSpec, backend: Backend, codec: TextCodec, item: Item, settings: RuntimeSettings
) -> str:
    text = (
        codec.render_chat([{"role": "user", "content": item.prompt}]) if item.chat else item.prompt
    )
    events = generate(
        spec,
        backend,
        codec.encode(text),
        item.most_tokens,
        SamplingSettings(),
        TextStream(codec, item.stop_strings),
        settings.max_sequence_tokens,
    )
    return "".join(event.text for event in events)


def summarize_task(items: list[Item], answers: list[tuple[str, str]], task: str) -> dict:
    correct = np.array(
        [
            [GRADERS[task](text, item.expected) for text in pair]
            for item, pair in zip(items, answers, strict=True)
        ],
        dtype=np.float64,
    )
    change = 100 * (correct[:, 1] - correct[:, 0])
    groups = np.array([item.group for item in items])
    return {
        "items": len(items),
        "reference_percent": 100 * float(correct[:, 0].mean()),
        "candidate_percent": 100 * float(correct[:, 1].mean()),
        "change_points": float(change.mean()),
        "change_interval": interval(bootstrap_means(change, np.arange(len(items)))),
        "same_answer_percent": 100 * float(np.mean([first == second for first, second in answers])),
        "groups": {
            str(group): [
                int((groups == group).sum()),
                *(100 * float(value) for value in correct[groups == group].mean(axis=0)),
            ]
            for group in dict.fromkeys(groups)
        },
        "records": [
            {"expected": item.expected, "reference": first, "candidate": second}
            for item, (first, second) in zip(items, answers, strict=True)
        ],
    }


def failed_limits(texts: dict[str, dict], tasks: dict[str, dict]) -> list[str]:
    failures = []
    for name, text in texts.items():
        if text["perplexity_increase_percent"] > PERPLEXITY_LIMIT_PERCENT:
            failures.append(f"{name}: perplexity")
        if text["agreement_percent"] < AGREEMENT_LIMIT_PERCENT:
            failures.append(f"{name}: agreement")
    for name, task in tasks.items():
        if task["change_points"] < -TASK_DROP_LIMIT_POINTS:
            failures.append(f"{name}: task score")
    return failures


def read_text(codec: TextCodec, path: Path, skip: int, tokens: int) -> tuple[np.ndarray, dict]:
    content = path.read_bytes()
    ids = codec.encode(content.decode("utf-8"))[skip : skip + tokens]
    if len(ids) < tokens:
        raise ValueError(f"{path} has too few tokens, {tokens} are needed after {skip}")
    return np.array(ids, dtype=np.int64), {
        "sha256": hashlib.sha256(content).hexdigest(),
        "skipped_tokens": skip,
        "ids_sha256": hashlib.sha256(np.array(ids, dtype="<u4").tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", choices=BACKENDS, default="metal")
    parser.add_argument("--candidate", choices=BACKENDS, required=True)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--text", type=Path, action="append", default=[])
    parser.add_argument("--skip-tokens", type=int, default=8192)
    parser.add_argument("--tokens", type=int, default=25600)
    parser.add_argument("--window-tokens", type=int, default=2048)
    parser.add_argument("--task", choices=GRADERS, action="append", default=[])
    parser.add_argument("--code", type=Path)
    parser.add_argument("--items", type=int, default=210)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if not arguments.text and not arguments.task:
        parser.error("choose at least one --text or --task")
    if "code" in arguments.task and arguments.code is None:
        parser.error("the code task needs --code")
    if min(arguments.tokens, arguments.window_tokens) < 2 or arguments.items < 1:
        parser.error("tokens and window tokens must be at least 2, items at least 1")
    if arguments.skip_tokens < 0 or arguments.seed < 0:
        parser.error("skip tokens and seed must not be negative")
    if len({path.name for path in arguments.text}) != len(arguments.text):
        parser.error("text files need different names")
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")

    settings = load_settings(arguments.settings)
    directory = verify_snapshot(arguments.manifest)
    spec = load_spec(directory)
    codec = TextCodec(directory)
    record = run_manifest() | {
        "reference": arguments.reference,
        "candidate": arguments.candidate,
        "settings": dataclasses.asdict(settings),
        "window_tokens": arguments.window_tokens,
        "seed": arguments.seed,
        "texts": {},
        "tasks": {},
    }
    backends = [
        open_backend(name, spec, read_weights(name, directory / WEIGHTS_NAME, spec), settings.gpu)
        for name in (arguments.reference, arguments.candidate)
    ]
    for path in arguments.text:
        ids, source = read_text(codec, path, arguments.skip_tokens, arguments.tokens)
        scores = score_text(*backends, ids, arguments.window_tokens)
        summary = summarize_scores(scores)
        record["texts"][path.name] = (
            source | summary | {"lengths": dict(length_slices(scores, arguments.window_tokens))}
        )
        print(path.name, json.dumps(summary, indent=2), flush=True)
    for task in dict.fromkeys(arguments.task):
        if task == "retrieval":
            items = retrieval_items(arguments.items, arguments.seed)
        elif task == "extraction":
            items = extraction_items(arguments.items, arguments.seed)
        else:
            items = code_items(arguments.code.read_text(encoding="utf-8"), arguments.items)
        answers = [
            tuple(answer(spec, backend, codec, item, settings) for backend in backends)
            for item in items
        ]
        summary = summarize_task(items, answers, task)
        record["tasks"][task] = summary
        shown = {name: value for name, value in summary.items() if name != "records"}
        print(task, json.dumps(shown, indent=2), flush=True)
    record["failed_limits"] = failed_limits(record["texts"], record["tasks"])
    record["swap_at_end"] = sysctl("vm.swapusage")
    print("failed limits:", ", ".join(record["failed_limits"]) or "none")
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
