"""Join the two sides into the per-operator comparison table.

Each side is measured in its own process. Match operator, family and input
variant before computing ``torch_ms / tp_ms``. Later directories override
earlier results for the same case.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os


def load(paths):
    rows = {}
    for path in paths:
        names = [path] if path.endswith(".json") else sorted(glob.glob(os.path.join(path, "*.json")))
        for name in names:
            with open(name) as handle:
                records = json.load(handle)
            if isinstance(records, dict):
                records = [records]
            for record in records:
                if not record.get("name"):
                    continue
                key = (record.get("family", ""), record["name"], record.get("variant"))
                rows[key] = record
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", nargs="+", required=True)
    parser.add_argument("--torch", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()

    tp_rows = load(options.tp)
    ref_rows = load(options.torch)

    table = []
    for key in dict.fromkeys([*tp_rows, *ref_rows]):
        family, name, variant = key
        row = tp_rows.get(key, {})
        ref = ref_rows.get(key, {})
        tp_ms = row.get("tp_ms")
        ref_ms = ref.get("torch_ms")
        tp_ok = row.get("status") in ("tp measured", "measured")
        ref_ok = ref.get("status") in ("torch measured", "measured")
        speedup = None
        if tp_ok and ref_ok and tp_ms and ref_ms:
            speedup = ref_ms / tp_ms
        table.append({
            "name": name,
            "family": family,
            "variant": variant,
            "tp_status": row.get("status", ""),
            "torch_status": ref.get("status", ""),
            "tp_ms": tp_ms,
            "torch_ms": ref_ms,
            "speedup": speedup,
            "parity": row.get("parity", ref.get("parity", "")),
            "reason": (row.get("reason") or ref.get("reason") or
                       ("missing TensorPlay case" if not row else
                        "missing torch_npu case" if not ref else "")),
        })

    paired = [r for r in table if r["speedup"] is not None and r["parity"] == "pass"]
    ahead = [r for r in paired if r["speedup"] > 1.0]
    behind = [r for r in paired if r["speedup"] < 1.0]
    ties = len(paired) - len(ahead) - len(behind)
    parity_failures = sum(r["speedup"] is not None and r["parity"] != "pass" for r in table)
    unpaired = sum(r["speedup"] is None for r in table)
    geo = (math.exp(sum(math.log(r["speedup"]) for r in paired) / len(paired))
           if paired else 0.0)

    ordered = sorted(table, key=lambda r: (
        r["speedup"] if r["speedup"] is not None else math.inf, r["family"], r["name"]))

    with open(options.out + ".csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "name", "family", "variant", "tp_status", "torch_status", "tp_ms",
            "torch_ms", "speedup", "parity", "reason",
        ])
        writer.writeheader()
        writer.writerows(ordered)

    lines = [
        "# Per-operator comparison against torch_npu",
        "",
        f"- paired: {len(paired)} (parity pass)",
        f"- ahead of torch_npu: {len(ahead)}",
        f"- behind: {len(behind)}",
        f"- tied: {ties}",
        f"- geometric mean: {geo:.3f}x",
        f"- paired timings without passing parity: {parity_failures}",
        f"- unpaired: {unpaired}",
        "",
        "| operator | family | variant | speedup | TP time | torch_npu time | parity | TP status | torch_npu status | reason |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for row in ordered:
        speedup = f"{row['speedup']:.2f}x" if row["speedup"] is not None else ""
        tp = f"{row['tp_ms'] * 1000:.2f}us" if row["tp_ms"] is not None else ""
        ref = f"{row['torch_ms'] * 1000:.2f}us" if row["torch_ms"] is not None else ""
        variant = row["variant"] if row["variant"] is not None else ""
        reason = " ".join(row["reason"].split()).replace("|", "/")
        parity = " ".join(row["parity"].split()).replace("|", "/")
        lines.append(
            f"| {row['name']} | {row['family']} | {variant} | {speedup} | {tp} | {ref} | "
            f"{parity} | {row['tp_status']} | {row['torch_status']} | {reason} |")
    with open(options.out + ".md", "w") as handle:
        handle.write("\n".join(lines) + "\n")

    print(f"paired {len(paired)} ahead {len(ahead)} behind {len(behind)} geomean {geo:.3f}x")
    print(f"written {options.out}.md / .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
