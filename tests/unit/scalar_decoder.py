import math


def matvec(weight, x, bias=None):
    result = []
    for row_index, row in enumerate(weight):
        total = 0.0 if bias is None else bias[row_index]
        for weight_value, x_value in zip(row, x, strict=True):
            total += weight_value * x_value
        result.append(total)
    return result


def rms_norm(x, gain, epsilon):
    mean_square = sum(value * value for value in x) / len(x)
    scale = 1.0 / math.sqrt(mean_square + epsilon)
    return [g * value * scale for g, value in zip(gain, x, strict=True)]


def silu(x):
    return x / (1.0 + math.exp(-x))


def softmax(scores):
    largest = max(scores)
    weights = [math.exp(score - largest) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def rotate_split_half(x, position, theta):
    half = len(x) // 2
    rotated = [0.0] * len(x)
    for i in range(half):
        angle = position * theta ** (-2 * i / len(x))
        a, b = x[i], x[i + half]
        rotated[i] = a * math.cos(angle) - b * math.sin(angle)
        rotated[i + half] = a * math.sin(angle) + b * math.cos(angle)
    return rotated


def split_heads(x, head_count):
    width = len(x) // head_count
    return [x[head * width : (head + 1) * width] for head in range(head_count)]


def contiguous_kv_head(query_head, query_heads, kv_heads):
    return query_head // (query_heads // kv_heads)


def decode(
    weights,
    ids,
    positions,
    *,
    layers,
    query_heads,
    kv_heads,
    epsilon,
    theta,
    tied=True,
    rotate=rotate_split_half,
    kv_head_for=contiguous_kv_head,
    visible_end=lambda row: row + 1,
):
    embedding = weights["model.embed_tokens.weight"]
    hidden = [list(embedding[token]) for token in ids]
    activations = {
        name: []
        for name in (
            "q_rotated",
            "k_rotated",
            "v",
            "attention_output",
            "mlp_output",
            "layer_output",
        )
    }
    activations["embedding"] = [list(row) for row in hidden]

    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        normalized = [
            rms_norm(row, weights[prefix + "input_layernorm.weight"], epsilon) for row in hidden
        ]
        q, k, v = [], [], []
        for row, position in zip(normalized, positions, strict=True):
            projected = {
                name: matvec(
                    weights[f"{prefix}self_attn.{name}_proj.weight"],
                    row,
                    weights[f"{prefix}self_attn.{name}_proj.bias"],
                )
                for name in "qkv"
            }
            q.append(
                [rotate(head, position, theta) for head in split_heads(projected["q"], query_heads)]
            )
            k.append(
                [rotate(head, position, theta) for head in split_heads(projected["k"], kv_heads)]
            )
            v.append(split_heads(projected["v"], kv_heads))

        attention_rows, mlp_rows, output_rows = [], [], []
        for row_index, residual in enumerate(hidden):
            joined = []
            for head in range(query_heads):
                kv_head = kv_head_for(head, query_heads, kv_heads)
                query = q[row_index][head]
                visible = range(min(visible_end(row_index), len(ids)))
                scores = [
                    sum(a * b for a, b in zip(query, k[s][kv_head], strict=True))
                    / math.sqrt(len(query))
                    for s in visible
                ]
                probabilities = softmax(scores)
                for channel in range(len(query)):
                    joined.append(
                        sum(
                            probability * v[s][kv_head][channel]
                            for s, probability in zip(visible, probabilities, strict=True)
                        )
                    )
            attention = matvec(weights[prefix + "self_attn.o_proj.weight"], joined)
            middle = [a + b for a, b in zip(residual, attention, strict=True)]
            mlp_input = rms_norm(
                middle, weights[prefix + "post_attention_layernorm.weight"], epsilon
            )
            gate = matvec(weights[prefix + "mlp.gate_proj.weight"], mlp_input)
            up = matvec(weights[prefix + "mlp.up_proj.weight"], mlp_input)
            mlp = matvec(
                weights[prefix + "mlp.down_proj.weight"],
                [silu(g) * u for g, u in zip(gate, up, strict=True)],
            )
            attention_rows.append(attention)
            mlp_rows.append(mlp)
            output_rows.append([a + b for a, b in zip(middle, mlp, strict=True)])

        hidden = output_rows
        activations["q_rotated"].append([list(heads) for heads in zip(*q, strict=True)])
        activations["k_rotated"].append([list(heads) for heads in zip(*k, strict=True)])
        activations["v"].append([list(heads) for heads in zip(*v, strict=True)])
        activations["attention_output"].append(attention_rows)
        activations["mlp_output"].append(mlp_rows)
        activations["layer_output"].append(output_rows)

    activations["final_norm"] = [
        rms_norm(row, weights["model.norm.weight"], epsilon) for row in hidden
    ]
    head = embedding if tied else weights["lm_head.weight"]
    logits = [matvec(head, row) for row in activations["final_norm"]]
    return logits, activations
