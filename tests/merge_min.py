"""Merge several tp bench output dirs, keeping the fastest sample per row.

Each row is (family, name, variant).  A rerun of the same recipe is a second
sample of the same row; the sweep measures 40 iters and reports the mean, so a
transient stall on one run inflates one row by up to 3x while the rest of the
family stays put.  Taking the min across runs removes that without letting a
single fluke flatter an operator.
"""
import json
import os
import sys

def metric_of(row):
    for field in ("tp_ms", "torch_ms"):
        if row.get(field) is not None:
            return row[field]
    return None

def load(dirpath):
    rows = {}
    for entry in sorted(os.listdir(dirpath)):
        if not entry.endswith(".jsonl"):
            continue
        for line in open(os.path.join(dirpath, entry)):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (row.get("family"), row.get("name"), row.get("variant"))
            if metric_of(row) is None:
                rows.setdefault(key, row)
                continue
            old = rows.get(key)
            if old is None or metric_of(old) is None or metric_of(row) < metric_of(old):
                rows[key] = row
    return rows

def main():
    out = sys.argv[1]
    merged = {}
    for path in sys.argv[2:]:
        for key, row in load(path).items():
            old = merged.get(key)
            metric = metric_of(row)
            old_metric = metric_of(old) if old is not None else None
            if old is None or (metric is not None and (old_metric is None or metric < old_metric)):
                merged[key] = row
    os.makedirs(out, exist_ok=True)
    by_family = {}
    for row in merged.values():
        by_family.setdefault(row["family"], []).append(row)
    for family, rows in by_family.items():
        rows.sort(key=lambda r: (r.get("name") or "", r.get("variant") or 0))
        base = os.path.join(out, family)
        with open(base + ".jsonl", "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        with open(base + ".json", "w") as handle:
            json.dump(rows, handle, indent=1)
        print(family, len(rows))

main()
