import argparse
import hashlib
import json
import platform
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import tokenizers
import torch
import transformers
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2 import modeling_qwen2

SEED = 7
CONTINUATION_TOKENS = 24
CAPTURED_POSITIONS = (0, 1, 15, 16, 17, 127, 511)
WEIGHT_SAMPLE_VALUES = 64

PASSAGE = (
    "A decoder reads one token at a time. Each layer stores a key and a value, "
    "and later tokens look back at every stored pair. "
)

TEXTS = {
    "plain": "The capital of France is",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n\treturn",
    "punctuation": 'Wait... "really?!" -- (yes); [no], {maybe}: 50% & $3.14 #1 @home',
    "whitespace": "  two leading\n\n\nthree newlines \t tab  and trailing  ",
    "composed": "café naïve Ångström",
    "decomposed": "café naïve Ångström",
    "mixed_scripts": "Hello 你好 привет مرحبا नमस्ते こんにちは",
    "emoji": "ok \U0001f44d\U0001f3fd \U0001f469‍\U0001f4bb \U0001f1ee\U0001f1f3 done",
    "rare_bytes": "\U00020bb7野家 \U0001d518\U0001d52b\U0001d526",
    "numbers": "1234567890 3.14159 0x7fff 1e-6",
    "repeated": "ab " * 12,
    "single": "A",
}

JOINS = {
    "inside_word": ("The trans", "former reads"),
    "space_before_word": ("The answer is ", "yes"),
    "newline_run": ("first\n", "\nsecond"),
}

CHATS = {
    "chat_default_system": [{"role": "user", "content": "Why cache keys?"}],
    "chat_explicit_system": [
        {"role": "system", "content": "Answer in one short sentence."},
        {"role": "user", "content": "What is a transformer?"},
    ],
    "chat_multi_turn": [
        {"role": "user", "content": "Pick a number between 1 and 10."},
        {"role": "assistant", "content": "7"},
        {"role": "user", "content": "Double it."},
    ],
    "chat_empty_user": [{"role": "user", "content": ""}],
    "chat_empty_system": [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Say hi."},
    ],
    "chat_unicode": [{"role": "user", "content": "Translate 你好 \U0001f44b to English.\n"}],
}

PASSAGE_LENGTHS = (1, 15, 16, 17, 127, 128, 512)

TOY_IDS = (5, 61, 0, 17, 17, 42, 3)
TOY_CONFIG = {
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "use_sliding_window": False,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@contextmanager
def capture(model, positions):
    tensors = {
        "embedding": [],
        "q_rotated": [],
        "k_rotated": [],
        "v": [],
        "attention_output": [],
        "mlp_output": [],
        "layer_output": [],
        "final_norm": [],
    }
    original_attention = modeling_qwen2.eager_attention_forward

    def keep(name, tensor):
        tensors[name].append(tensor[0].index_select(-2, positions).numpy().copy())

    def capture_attention(module, query, key, value, *arguments, **keywords):
        keep("q_rotated", query)
        keep("k_rotated", key)
        keep("v", value)
        return original_attention(module, query, key, value, *arguments, **keywords)

    def output_hook(name):
        def hook(module, inputs, output):
            keep(name, output[0] if isinstance(output, tuple) else output)

        return hook

    handles = [
        model.model.embed_tokens.register_forward_hook(output_hook("embedding")),
        model.model.norm.register_forward_hook(output_hook("final_norm")),
    ]
    for layer in model.model.layers:
        handles.append(layer.self_attn.register_forward_hook(output_hook("attention_output")))
        handles.append(layer.mlp.register_forward_hook(output_hook("mlp_output")))
        handles.append(layer.register_forward_hook(output_hook("layer_output")))
    modeling_qwen2.eager_attention_forward = capture_attention
    try:
        yield tensors
    finally:
        modeling_qwen2.eager_attention_forward = original_attention
        for handle in handles:
            handle.remove()


def last_logits(model, ids):
    output = model(torch.tensor([ids]), use_cache=False, num_logits_to_keep=1)
    return output.logits[0, -1].numpy()


def captured_forward(model, ids, positions):
    plain_logits = last_logits(model, ids)
    with capture(model, torch.tensor(positions)) as tensors:
        captured_logits = last_logits(model, ids)
    if not np.array_equal(plain_logits, captured_logits):
        raise RuntimeError("capturing activations changed the logits")
    arrays = {name: np.stack(values) for name, values in tensors.items()}
    for name in ("embedding", "final_norm"):
        arrays[name] = arrays[name][0]
    return arrays, plain_logits


def greedy_continuation(model, ids, first_logits, stop_ids):
    history = list(ids)
    logits = [first_logits]
    generated = [int(np.argmax(first_logits))]
    while generated[-1] not in stop_ids and len(generated) < CONTINUATION_TOKENS:
        history.append(generated[-1])
        logits.append(last_logits(model, history))
        generated.append(int(np.argmax(logits[-1])))
    return generated, np.stack(logits)


def text_fixtures(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    texts = {}
    for name, text in TEXTS.items():
        ids = encode(text)
        texts[name] = {"text": text, "ids": ids, "decoded": tokenizer.decode(ids)}
    joins = {}
    for name, (left, right) in JOINS.items():
        joins[name] = {
            "left": left,
            "right": right,
            "left_ids": encode(left),
            "right_ids": encode(right),
            "joined_ids": encode(left + right),
        }
    chats = {}
    for name, messages in CHATS.items():
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        chats[name] = {"messages": messages, "rendered": rendered, "ids": encode(rendered)}
    return {"texts": texts, "joins": joins, "chats": chats}


def forward_inputs(tokenizer, text):
    inputs = {name: entry["ids"] for name, entry in text["texts"].items()}
    inputs |= {name: entry["ids"] for name, entry in text["chats"].items()}
    passage_ids = tokenizer.encode(PASSAGE * 32, add_special_tokens=False)
    inputs |= {f"passage_{length}": passage_ids[:length] for length in PASSAGE_LENGTHS}
    return inputs


def weight_samples(model):
    samples = {}
    for name, parameter in model.named_parameters():
        values = parameter.detach().flatten()
        samples[name] = torch.cat(
            (values[:WEIGHT_SAMPLE_VALUES], values[-WEIGHT_SAMPLE_VALUES:])
        ).numpy()
    return samples


def environment():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "numpy": np.__version__,
        "modeling_qwen2_sha256": sha256_file(Path(modeling_qwen2.__file__)),
        "threads": torch.get_num_threads(),
        "dtype": "float32",
        "attention": "eager",
        "seed": SEED,
    }


def export_checkpoint(snapshot, destination):
    destination.mkdir(parents=True)
    cases_directory = destination / "cases"
    cases_directory.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    model = Qwen2ForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype="auto",
        attn_implementation="eager",
    )
    model = model.to(torch.float32).eval()
    stop_ids = model.generation_config.eos_token_id
    text = text_fixtures(tokenizer)
    save_json(destination / "text.json", text)
    np.savez(destination / "weight_samples.npz", **weight_samples(model))
    cases = {}
    for name, ids in forward_inputs(tokenizer, text).items():
        positions = sorted(
            {position for position in CAPTURED_POSITIONS if position < len(ids)} | {len(ids) - 1}
        )
        arrays, logits = captured_forward(model, ids, positions)
        generated, step_logits = greedy_continuation(model, ids, logits, stop_ids)
        top_two = np.sort(step_logits, axis=-1)[:, -2:]
        np.savez(
            cases_directory / f"{name}.npz",
            ids=np.array(ids, dtype=np.int64),
            positions=np.array(positions, dtype=np.int64),
            generated_ids=np.array(generated, dtype=np.int64),
            step_logits=step_logits,
            **arrays,
        )
        cases[name] = {
            "prompt_tokens": len(ids),
            "generated_tokens": len(generated),
            "stopped": generated[-1] in stop_ids,
            "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
            "smallest_top_two_gap": float(np.min(top_two[:, 1] - top_two[:, 0])),
        }
        print(f"{name}: {len(ids)} prompt, {len(generated)} generated", flush=True)
    exported = sorted(path for path in destination.rglob("*") if path.is_file())
    save_json(
        destination / "index.json",
        {
            "environment": environment(),
            "inputs_sha256": {
                name: sha256_file(snapshot / name)
                for name in ("config.json", "model.safetensors", "tokenizer.json")
            },
            "stop_ids": stop_ids,
            "cases": cases,
            "files_sha256": {
                str(path.relative_to(destination)): sha256_file(path) for path in exported
            },
        },
    )


def toy_weights(model):
    generator = np.random.default_rng(SEED)
    weights = {}
    for name, parameter in model.state_dict().items():
        shape = tuple(parameter.shape)
        if name.endswith("norm.weight"):
            weights[name] = generator.uniform(0.5, 1.5, shape)
        else:
            weights[name] = generator.normal(0.0, 0.4, shape)
    return weights


def toy_forward(weights, tied):
    config = Qwen2Config(**TOY_CONFIG, tie_word_embeddings=tied, attn_implementation="eager")
    model = Qwen2ForCausalLM(config).double().eval()
    model.load_state_dict(
        {name: torch.from_numpy(array) for name, array in weights.items()}, strict=True
    )
    positions = torch.arange(len(TOY_IDS))
    with capture(model, positions) as tensors:
        logits = model(torch.tensor([TOY_IDS]), use_cache=False).logits[0].numpy()
    return tensors, logits


def export_toy(destination):
    config = Qwen2Config(**TOY_CONFIG, tie_word_embeddings=False)
    untied_weights = toy_weights(Qwen2ForCausalLM(config).double())
    tied_weights = untied_weights | {"lm_head.weight": untied_weights["model.embed_tokens.weight"]}
    tensors, tied_logits = toy_forward(tied_weights, tied=True)
    _, untied_logits = toy_forward(untied_weights, tied=False)
    arrays = {f"activation.{name}": np.stack(values) for name, values in tensors.items()}
    with destination.open("xb") as file:
        np.savez_compressed(
            file,
            ids=np.array(TOY_IDS, dtype=np.int64),
            tied_logits=tied_logits,
            untied_logits=untied_logits,
            **{f"weight.{name}": array for name, array in untied_weights.items()},
            **arrays,
        )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    checkpoint = commands.add_parser("checkpoint")
    checkpoint.add_argument("--snapshot", type=Path, required=True)
    checkpoint.add_argument("--out", type=Path, required=True)
    toy = commands.add_parser("toy")
    toy.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()

    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        if arguments.command == "checkpoint":
            export_checkpoint(arguments.snapshot, arguments.out)
        else:
            export_toy(arguments.out)


if __name__ == "__main__":
    main()
