import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

ADJECTIVES = (
    "amber",
    "brisk",
    "calm",
    "dusty",
    "eager",
    "faded",
    "gentle",
    "hollow",
    "ivory",
    "jolly",
    "keen",
    "lucky",
)
NOUNS = (
    "anchor",
    "beacon",
    "canyon",
    "dolphin",
    "engine",
    "falcon",
    "garden",
    "harbor",
    "island",
    "jungle",
    "kettle",
    "lantern",
)
PEOPLE = ("Amina", "Boris", "Chen", "Dalia", "Emeka", "Freya", "Goran", "Hana", "Ivan", "Jorge")
CITIES = ("Lisbon", "Nairobi", "Osaka", "Quito", "Riga", "Tunis", "Vienna", "Warsaw")
GOODS = ("valves", "lamps", "chairs", "cables", "filters", "gears", "mirrors", "pumps")
ORDER_SENTENCES = (
    "{person} ordered {quantity} {item} for delivery to {city}.",
    "Please send {quantity} {item} to {city}, the buyer is {person}.",
    "A shipment of {quantity} {item} leaves for {city} tomorrow, paid for by {person}.",
    "The office in {city} expects {quantity} {item} that {person} bought last week.",
)
RECORD_COUNTS = (16, 48, 112)
CODE_CONTEXT_LINES = 40
SHORTEST_CODE_LINE = 12


@dataclass(frozen=True)
class Item:
    prompt: str
    chat: bool
    expected: str
    group: str
    stop_strings: tuple[str, ...]
    most_tokens: int


def retrieval_items(count: int, seed: int) -> list[Item]:
    generator = np.random.default_rng(seed)
    names = [f"{adjective} {noun}" for adjective in ADJECTIVES for noun in NOUNS]
    per_size = -(-count // len(RECORD_COUNTS))
    items = []
    for index in range(count):
        records = RECORD_COUNTS[index % len(RECORD_COUNTS)]
        chosen = [names[name] for name in generator.permutation(len(names))[:records]]
        codes = generator.choice(np.arange(10_000, 100_000), size=records, replace=False)
        target = (2 * (index // len(RECORD_COUNTS)) + 1) * records // (2 * per_size)
        listing = "\n".join(
            f"The code for {name} is {code}." for name, code in zip(chosen, codes, strict=True)
        )
        items.append(
            Item(
                prompt=f"{listing}\n\nWhat is the code for {chosen[target]}? "
                "Reply with the code only.",
                chat=True,
                expected=str(codes[target]),
                group=f"{records} records",
                stop_strings=(),
                most_tokens=12,
            )
        )
    return items


def extraction_items(count: int, seed: int) -> list[Item]:
    generator = np.random.default_rng(seed)
    items = []
    for index in range(count):
        fields = {
            "person": str(generator.choice(PEOPLE)),
            "quantity": int(generator.integers(2, 1000)),
            "item": str(generator.choice(GOODS)),
            "city": str(generator.choice(CITIES)),
        }
        sentence = ORDER_SENTENCES[index % len(ORDER_SENTENCES)].format(**fields)
        items.append(
            Item(
                prompt=f"{sentence}\n\nReturn the order as one line of JSON with the keys "
                "person, quantity, item and city. Quantity is a number. Return only the JSON.",
                chat=True,
                expected=json.dumps(fields),
                group=f"sentence {index % len(ORDER_SENTENCES) + 1}",
                stop_strings=(),
                most_tokens=64,
            )
        )
    return items


def code_items(source: str, count: int) -> list[Item]:
    lines = source.splitlines()
    usable = [
        index
        for index in range(CODE_CONTEXT_LINES, len(lines))
        if len(lines[index].strip()) >= SHORTEST_CODE_LINE
    ]
    if len(usable) < count:
        raise ValueError(f"the code has {len(usable)} usable lines, {count} are needed")
    items = []
    for position in range(count):
        index = usable[position * len(usable) // count]
        line = lines[index]
        shown = len(line) - len(line.lstrip()) + len(line.strip()) // 2
        context = "\n".join(lines[index - CODE_CONTEXT_LINES : index])
        items.append(
            Item(
                prompt=f"{context}\n{line[:shown]}",
                chat=False,
                expected=line[shown:],
                group="next line",
                stop_strings=("\n",),
                most_tokens=48,
            )
        )
    return items


def same_text(answer: str, expected: str) -> bool:
    return answer.strip() == expected.strip()


def same_number(answer: str, expected: str) -> bool:
    return answer.strip().rstrip(".") == expected


def same_fields(answer: str, expected: str) -> bool:
    text = answer.strip().removeprefix("```json").removesuffix("```")
    try:
        return json.loads(text) == json.loads(expected)
    except (ValueError, RecursionError):
        return False


GRADERS: dict[str, Callable[[str, str], bool]] = {
    "retrieval": same_number,
    "extraction": same_fields,
    "code": same_text,
}
