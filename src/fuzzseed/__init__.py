"""Seed quota table (per-format build).

Each format gets its own seed quota, fitted on that format's rows alone, so
easy formats stop burning slots and hard formats get the depth they need.
The table is nibble-packed: one 4-bit quota (0..8) per format, plus a global
fallback quota for formats never seen during fitting.

Layout: magic (3B) | default quota (1B) | format count (1B) | quotas (2 per byte).
14 formats -> 12 bytes; the 24-byte ceiling holds up to 38 formats.
"""

from __future__ import annotations

_MAGIC = b"FS1"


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
        row = (int(sample["rank"]), 1 if sample["useful"] else 0)
        rows_by_fmt.setdefault(int(sample["fmt"]), []).append(row)
        all_rows.append(row)
    default = _best_quota(all_rows) if all_rows else 0
    if not rows_by_fmt:
        return {"quotas": [], "default": default}
    max_fmt = max(rows_by_fmt)
    quotas = [default] * (max_fmt + 1)
    for fmt, rows in rows_by_fmt.items():
        quotas[fmt] = _best_quota(rows)
    return {"quotas": quotas, "default": default}


def score(model, queries):
    quotas = model.get("quotas") or []
    default = int(model.get("default", 0))
    preds = []
    for q in queries:
        fmt = int(q["fmt"])
        quota = quotas[fmt] if 0 <= fmt < len(quotas) else default
        preds.append(1 if int(q["rank"]) < quota else 0)
    return preds


def serialize(model):
    quotas = [int(v) for v in model.get("quotas") or []]
    default = int(model.get("default", 0))
    if not 0 <= default <= 15 or any(not 0 <= v <= 15 for v in quotas):
        raise ValueError("quota out of nibble range")
    if len(quotas) > 255:
        raise ValueError("too many formats")
    out = bytearray(_MAGIC)
    out.append(default)
    out.append(len(quotas))
    for i in range(0, len(quotas), 2):
        hi = quotas[i]
        lo = quotas[i + 1] if i + 1 < len(quotas) else 0
        out.append((hi << 4) | lo)
    return bytes(out)


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 2:
        raise ValueError("bad seed table")
    default = data[len(_MAGIC)]
    count = data[len(_MAGIC) + 1]
    body = data[len(_MAGIC) + 2:]
    if len(body) != (count + 1) // 2:
        raise ValueError("bad seed table")
    quotas = []
    for byte in body:
        quotas.append(byte >> 4)
        quotas.append(byte & 0x0F)
    return {"quotas": quotas[:count], "default": default}
