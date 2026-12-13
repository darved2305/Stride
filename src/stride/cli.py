import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

from stride.config import load_spec
from stride.generation import RequestError, generate, validate_request
from stride.loading import load_weights
from stride.manifest import WEIGHTS_NAME, verify_snapshot
from stride.runtime import BACKENDS, BackendError, open_backend
from stride.sampling import SAMPLING_ORDER, SamplingError, SamplingSettings
from stride.settings import SettingsError, load_settings
from stride.text import TextCodec, TextError, TextStream

EXIT_INVALID_INPUT = 2
EXIT_MODEL_FAILURE = 3
EXIT_INTERRUPTED = 130
EXIT_OUTPUT_CLOSED = 141


def parse_arguments(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="stride")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, default=BACKENDS[0])
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="raw prompt, or - to read standard input")
    prompt.add_argument(
        "--chat", help="JSON file of role/content messages, or - for standard input"
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settings", type=Path, help="JSON file of limits and tuning values")
    parser.add_argument("--stop", action="append", default=[])
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--speculate", action="store_true")
    parser.add_argument("--show-ids", action="store_true")
    parser.add_argument("--timing-json", type=Path)
    return parser.parse_args(arguments)


def read_text(source: str, max_bytes: int) -> str:
    try:
        if source != "-":
            with Path(source).open("rb") as file:
                content = file.read(max_bytes + 1)
        elif sys.stdin is not None:
            content = sys.stdin.buffer.read(max_bytes + 1)
        else:
            raise RequestError("standard input is closed")
    except OSError as error:
        raise RequestError(f"cannot read input: {error}") from error
    if len(content) > max_bytes:
        raise RequestError(f"input exceeds {max_bytes} bytes")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RequestError(f"input is not valid UTF-8: {error}") from error


def read_prompt(arguments: argparse.Namespace, codec: TextCodec, max_bytes: int) -> str:
    if arguments.chat is None:
        return read_text("-", max_bytes) if arguments.prompt == "-" else arguments.prompt
    try:
        messages = json.loads(read_text(arguments.chat, max_bytes))
    except RequestError:
        raise
    except (ValueError, RecursionError) as error:
        raise RequestError(f"chat is not valid JSON: {error}") from error
    return codec.render_chat(messages)


def check_timing_path(path: Path) -> None:
    if path.exists():
        raise RequestError(f"{path} already exists")
    if not path.parent.is_dir():
        raise RequestError(f"{path.parent} is not a directory")


def run(arguments: argparse.Namespace) -> None:
    settings = load_settings(arguments.settings)
    sampling = SamplingSettings(
        temperature=arguments.temperature,
        top_k=arguments.top_k,
        min_p=arguments.min_p,
        top_p=arguments.top_p,
        repetition_penalty=arguments.repetition_penalty,
        seed=arguments.seed,
    )
    if arguments.timing_json is not None:
        check_timing_path(arguments.timing_json)
    started = time.perf_counter()
    directory = verify_snapshot(arguments.manifest)
    spec = load_spec(directory)
    codec = TextCodec(directory)
    prompt_ids = codec.encode(read_prompt(arguments, codec, settings.max_prompt_bytes))
    validate_request(spec, prompt_ids, arguments.max_tokens, settings.max_sequence_tokens)
    text_stream = TextStream(codec, tuple(arguments.stop))
    weights = load_weights(directory / WEIGHTS_NAME, spec)
    backend = open_backend(arguments.backend, spec, weights, settings.gpu)
    del weights
    ready = time.perf_counter()

    generated_ids, token_seconds = [], []
    finish_reason = None
    for event in generate(
        spec,
        backend,
        prompt_ids,
        arguments.max_tokens,
        sampling,
        text_stream,
        settings.max_sequence_tokens,
        use_cache=not arguments.no_cache,
        speculation=settings.speculation if arguments.speculate else None,
    ):
        token_seconds.append(time.perf_counter() - ready)
        generated_ids.append(event.token)
        finish_reason = event.finish_reason
        sys.stdout.write(event.text)
        sys.stdout.flush()
    if sys.stdout.isatty():
        print()

    if arguments.show_ids:
        print(json.dumps({"prompt": prompt_ids, "generated": generated_ids}), file=sys.stderr)
    if arguments.timing_json is not None:
        record = {
            "backend": arguments.backend,
            "settings": dataclasses.asdict(settings),
            "sampling": dataclasses.asdict(sampling),
            "sampling_order": SAMPLING_ORDER,
            "cache": not arguments.no_cache,
            "speculation": arguments.speculate,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(generated_ids),
            "finish_reason": finish_reason,
            "load_seconds": ready - started,
            "token_seconds": token_seconds,
        }
        with arguments.timing_json.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2)
            file.write("\n")


def main(arguments: list[str] | None = None) -> int:
    parsed = parse_arguments(arguments)
    if sys.stdout is None:
        print("invalid input: standard output is closed", file=sys.stderr)
        return EXIT_INVALID_INPUT
    sys.stdout.reconfigure(encoding="utf-8", newline="")
    try:
        run(parsed)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_OUTPUT_CLOSED
    except (RequestError, SamplingError, SettingsError, TextError) as error:
        print(f"invalid input: {error}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except (OSError, ValueError, FloatingPointError, BackendError, MemoryError) as error:
        print(f"model failure: {error}", file=sys.stderr)
        return EXIT_MODEL_FAILURE
    return 0


if __name__ == "__main__":
    sys.exit(main())
