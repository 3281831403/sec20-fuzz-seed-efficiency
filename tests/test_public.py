"""Public acceptance tests for sec20-fuzz-seed-efficiency.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import fuzzseed as mod

QUALITY_MIN = 0.86
SIZE_MAX = 24


def _limits(space, dist):
    if space <= 4:
        return [3] * space
    return [1 + (fmt * 5 + dist) % 7 for fmt in range(space)]


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 12
    if n_samples is None:
        n_samples = 1800
    if n_queries is None:
        n_queries = 720
    flip = (0.03, 0.05, 0.04, 0.05)[dist % 4]
    rng = random.Random(seed)
    limits = _limits(space, dist)

    def draw():
        fmt = rng.randrange(space)
        rank = rng.randrange(8)
        label = 1 if rank < limits[fmt] else 0
        if rng.random() < flip:
            label = 1 - label
        return fmt, rank, label

    samples = []
    for _ in range(n_samples):
        fmt, rank, label = draw()
        samples.append({"fmt": fmt, "rank": rank, "useful": label})
    queries = []
    truth = []
    for _ in range(n_queries):
        fmt, rank, label = draw()
        queries.append({"fmt": fmt, "rank": rank})
        truth.append(label)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    tp = fp = fn = 0
    for pred, want in zip(preds, truth):
        if pred and want:
            tp += 1
        elif pred and not want:
            fp += 1
        elif want and not pred:
            fn += 1
    if tp == 0:
        return 0.0
    precision = tp / float(tp + fp)
    recall = tp / float(tp + fn)
    return 0.6 * recall + 0.4 * precision



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX

def test_mixed_format_corpus():
    _assert_balanced(101, dist=0, space=10)

def test_shallow_format_corpus():
    _assert_balanced(102, dist=1, space=12)

def test_deep_format_corpus():
    _assert_balanced(103, dist=2, space=14)

def test_wide_format_corpus():
    _assert_balanced(104, dist=3, space=12, n_samples=2600, n_queries=1000)

def test_seed_table_is_stable():
    first = measure(mod, 105, dist=1, space=12)
    second = measure(mod, 105, dist=1, space=12)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
