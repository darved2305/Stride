import numpy as np
import pytest

from stride import _native
from stride.sampling import SamplingSettings
from stride.scheduler import QueueFullError, Scheduler, Sequence
from stride.settings import ServingSettings


def make_scheduler(toy_spec, **changes):
    settings = ServingSettings(
        **{"rows_per_step": 20, "prompt_rows_per_request": 8, "capacity_pages": 8}
        | {"tokens_per_page": 8}
        | changes
    )
    storage = _native.PagedStorage(toy_spec, settings.capacity_pages, settings.tokens_per_page)
    return Scheduler(storage, settings), storage


def make_sequence(prompt_tokens, new_tokens=4, first=0):
    return Sequence(list(range(first, first + prompt_tokens)), new_tokens, SamplingSettings(), None)


def run(chunks):
    for chunk in chunks:
        sequence = chunk.sequence
        finished = chunk.reaches_the_end
        sequence.fed_tokens += chunk.tokens
        if finished:
            sequence.history.append(0)


def shape(chunks, sequences):
    return [(sequences.index(chunk.sequence), chunk.tokens) for chunk in chunks]


def test_prompts_are_split_and_decoding_goes_first(toy_spec):
    scheduler, _ = make_scheduler(toy_spec)
    sequences = [make_sequence(3), make_sequence(20, first=100), make_sequence(10, first=200)]
    for sequence in sequences:
        scheduler.submit(sequence)
    seen = []
    for _ in range(4):
        chunks = scheduler.plan()
        seen.append(shape(chunks, sequences))
        run(chunks)
    assert seen == [
        [(0, 3), (1, 8), (2, 8)],
        [(0, 1), (1, 8), (2, 2)],
        [(0, 1), (2, 1), (1, 4)],
        [(0, 1), (1, 1), (2, 1)],
    ]


def test_only_the_last_prompt_chunk_is_scored(toy_spec):
    scheduler, _ = make_scheduler(toy_spec)
    sequence = make_sequence(10)
    scheduler.submit(sequence)
    items = []
    for _ in range(3):
        chunks = scheduler.plan()
        items.append(chunks[0].batch_item())
        run(chunks)
    assert [item.logit_rows for item in items] == [0, 1, 1]
    assert [list(item.ids) for item in items] == [list(range(8)), [8, 9], [0]]


def test_every_step_advances_every_decoding_sequence_within_the_row_limit(toy_spec):
    generator = np.random.default_rng(0)
    scheduler, storage = make_scheduler(toy_spec, rows_per_step=6, most_active=4, most_waiting=50)
    sequences = [
        make_sequence(int(generator.integers(1, 30)), int(generator.integers(1, 12)), 50 * index)
        for index in range(40)
    ]
    for sequence in sequences:
        scheduler.submit(sequence)
    started = []
    for _ in range(2000):
        chunks = scheduler.plan()
        if not chunks:
            break
        assert sum(chunk.tokens for chunk in chunks) <= 6
        planned = [chunk.sequence for chunk in chunks]
        assert len(set(map(id, planned))) == len(planned)
        assert all(
            sequence in planned for sequence in scheduler.active if sequence.generated_tokens
        )
        started += [sequence for sequence in scheduler.active if sequence not in started]
        run(chunks)
        for sequence in list(scheduler.active):
            if sequence.generated_tokens == sequence.max_new_tokens:
                assert sequence.fed_tokens == sequence.most_cached_tokens
                scheduler.remove(sequence)
    assert started == sequences
    assert not scheduler.active
    assert not scheduler.waiting
    assert storage.usage().free_pages == 8


def test_first_waiting_request_is_never_overtaken(toy_spec):
    scheduler, _ = make_scheduler(toy_spec)
    large = make_sequence(40)
    blocked, small = make_sequence(40, first=100), make_sequence(2, first=200)
    for sequence in (large, blocked, small):
        scheduler.submit(sequence)
    scheduler.plan()
    assert scheduler.active == [large]
    scheduler.remove(large)
    scheduler.plan()
    assert scheduler.active == [blocked, small]


def test_queue_and_memory_limits(toy_spec):
    scheduler, storage = make_scheduler(toy_spec, most_active=1, most_waiting=1)
    with pytest.raises(ValueError, match="more memory"):
        scheduler.submit(make_sequence(62, 4))
    scheduler.submit(make_sequence(61, 4))
    waiting = make_sequence(1)
    scheduler.submit(waiting)
    with pytest.raises(QueueFullError):
        scheduler.submit(make_sequence(1))
    scheduler.remove(waiting)
    scheduler.submit(make_sequence(1))
    assert storage.usage().promised_pages == 0


def test_paused_sequences_are_skipped(toy_spec):
    scheduler, _ = make_scheduler(toy_spec)
    first, second = make_sequence(2), make_sequence(2)
    scheduler.submit(first)
    scheduler.submit(second)
    run(scheduler.plan())
    first.paused = True
    assert [chunk.sequence for chunk in scheduler.plan()] == [second]


def test_a_request_waits_while_its_prompt_pages_are_still_being_computed(toy_spec):
    scheduler, _ = make_scheduler(toy_spec, capacity_pages=16)
    owner, follower, other = make_sequence(20), make_sequence(19), make_sequence(19, first=50)
    for sequence in (owner, follower, other):
        scheduler.submit(sequence)
    seen = []
    for _ in range(3):
        chunks = scheduler.plan()
        seen.append(shape(chunks, [owner, follower, other]))
        run(chunks)
    assert seen == [[(0, 8), (2, 8)], [(0, 8), (2, 8)], [(0, 4), (2, 3), (1, 8)]]
