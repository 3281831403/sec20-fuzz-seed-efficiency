"""Seed quota table (current build).

Every format gets the same number of seeds, fitted once on the whole corpus.
That keeps the table at a handful of bytes and works while the formats need the
same depth, but it over-runs easy formats and under-runs hard ones.
"""

from __future__ import annotations

_MAGIC = b"FS0"


def _score(rows, quota):
    tp = fp = fn = 0
    for rank, label in rows:
        pred = 1 if rank < quota else 0
        if pred and label:
            tp += 1
        elif pred and not label:
            fp += 1
        elif label and not pred:
            fn += 1
    if tp == 0:
        return 0.0
    precision = tp / float(tp + fp)
    recall = tp / float(tp + fn)
    return 0.6 * recall + 0.4 * precision


def fit(samples):
    rows = [(int(sample["rank"]), 1 if sample["useful"] else 0) for sample in samples]
    best_quota = 0
    best_score = -1.0
    for quota in range(0, 9):
        score = _score(rows, quota)
        if score > best_score:
            best_score = score
            best_quota = quota
    return {"quota": best_quota}


def score(model, queries):
    quota = model["quota"]
    return [1 if int(q["rank"]) < quota else 0 for q in queries]


def serialize(model):
    return _MAGIC + bytes([int(model["quota"])])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + 1:
        raise ValueError("bad seed table")
    return {"quota": data[len(_MAGIC)]}
