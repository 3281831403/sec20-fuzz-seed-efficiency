"""Seed quota table (current build).

Each format gets its own quota, fitted on that format's rows alone.  Easy
formats (whose useful seeds run out after a rank or two) stop early instead of
burning slots, while hard formats keep the depth they need.

Table layout (one byte per format, hard-capped at 24 bytes)::

    b"FS0" | fallback_quota | quota_fmt0 | quota_fmt1 | ...

``fallback_quota`` covers formats absent from the table (unseen at fit time or
beyond the byte cap).  A legacy 4-byte table (``b"FS0"`` + a single global
quota) still deserializes: its byte becomes the fallback for every format.
"""

from __future__ import annotations

_MAGIC = b"FS0"
_SIZE_MAX = 24
# payload = 1 fallback byte + one quota byte per format
_HEADER_LEN = len(_MAGIC) + 1
_QUOTA_CAP = _SIZE_MAX - _HEADER_LEN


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


def _best_quota(rows):
    """Quota in 0..8 maximizing the F-beta-style score on one format's rows.

    Ties resolve to the smaller quota (the scan only replaces on a strict
    improvement), which spends fewer slots when extra depth buys nothing.
    """
    best_quota = 0
    best_score = -1.0
    for quota in range(0, 9):
        score = _score(rows, quota)
        if score > best_score:
            best_score = score
            best_quota = quota
    return best_quota


def fit(samples):
    rows_by_fmt = {}
    all_rows = []
    for sample in samples:
        fmt = int(sample["fmt"])
        rank = int(sample["rank"])
        label = 1 if sample["useful"] else 0
        rows_by_fmt.setdefault(fmt, []).append((rank, label))
        all_rows.append((rank, label))

    # Fallback for formats the training corpus never saw.
    fallback = _best_quota(all_rows)

    max_fmt = max(rows_by_fmt) if rows_by_fmt else -1
    quotas = [
        _best_quota(rows_by_fmt[fmt]) if fmt in rows_by_fmt else fallback
        for fmt in range(max_fmt + 1)
    ]
    return {"quotas": quotas, "fallback": fallback}


def score(model, queries):
    quotas = model["quotas"]
    fallback = model["fallback"]
    preds = []
    for q in queries:
        fmt = int(q["fmt"])
        quota = quotas[fmt] if 0 <= fmt < len(quotas) else fallback
        preds.append(1 if int(q["rank"]) < quota else 0)
    return preds


def serialize(model):
    fallback = int(model["fallback"])
    quotas = [int(q) for q in model["quotas"]][:_QUOTA_CAP]
    return _MAGIC + bytes([fallback]) + bytes(quotas)


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < _HEADER_LEN:
        raise ValueError("bad seed table")
    if len(data) == len(_MAGIC) + 1:
        # Legacy table: one global quota for every format.
        return {"quotas": [], "fallback": data[len(_MAGIC)]}
    return {
        "fallback": data[len(_MAGIC)],
        "quotas": list(data[_HEADER_LEN:]),
    }
