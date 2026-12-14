import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx import nn
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.generate import generate_step

INT8_GROUP = 64


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=("float16", "int8"), required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--runs", type=int, required=True)
    arguments = parser.parse_args()
    model, _ = load(arguments.model)
    if arguments.precision == "int8":
        nn.quantize(model, group_size=INT8_GROUP, bits=8)
    else:
        model.update(tree_map(lambda weight: weight.astype(mx.float16), model.parameters()))
    mx.eval(model.parameters())
    prompt = mx.array(json.loads(arguments.prompt.read_text(encoding="utf-8")))
    runs = []
    for _ in range(arguments.runs + 1):
        started_ns = time.perf_counter_ns()
        token_ns, generated_ids = [], []
        for token, _ in generate_step(prompt, model, max_tokens=arguments.output_tokens):
            token_ns.append(time.perf_counter_ns() - started_ns)
            generated_ids.append(int(token))
        runs.append({"censored": False, "token_ns": token_ns, "generated_ids": generated_ids})
    print(
        json.dumps(
            {"version": f"mlx-lm {mlx_lm.__version__}, mlx {mx.__version__}", "runs": runs[1:]}
        )
    )


if __name__ == "__main__":
    main()
