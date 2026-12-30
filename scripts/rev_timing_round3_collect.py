#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect the timing reports of one session into summary.json and summary.md.

    python scripts/rev_timing_round3_collect.py --dir reports/revision/timing_r3

Two clock boundaries are reported for every chain, both against the retraining
of the same session:

core   updates:    reading the count table, scanning the increment, updating the
                   vocabulary, retrieving replayed text, training (three updates)
       retraining: vocabulary scan + training
whole  updates:    wall time of the three update calls (core + loading the
                   previous model, saving the new model and its vectors, writing
                   the count table, the manifest) + counting the base corpus once
       retraining: wall time of the whole process (start, scan, training, saving)

Seconds are averaged over repeats only if the repeats ran at one speed
(retraining times within --tolerance of each other); otherwise the summary
says so and gives the ratios per repeat.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

NAME = re.compile(r"timing\.(increment|cumulative|replay)\.a([\d.]+)\.e(\d+)\.r(\d+)\.json$")


def chain(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    u = d["updates"]
    part = lambda key: sum(x["bookkeeping"].get("timing", {}).get(key, 0.0) for x in u)
    train = sum(x["train_seconds"] for x in u)
    book = sum(x["bookkeeping_seconds"] for x in u)
    wall = sum(x["wall_seconds"] for x in u)
    base = (d.get("base_count_table") or {}).get("seconds", 0.0)
    return {"core_seconds": train + book, "train_seconds": train, "bookkeeping_seconds": book,
            "count_table_load_seconds": part("count_table_load_seconds"),
            "vocabulary_scan_seconds": part("vocabulary_scan_seconds"),
            "vocabulary_update_seconds": part("vocabulary_update_seconds"),
            "replay_retrieval_seconds": part("replay_retrieval_seconds"),
            "count_table_save_seconds": part("count_table_save_seconds"),
            "base_count_seconds": base,
            "model_load_save_seconds": wall - train - book - part("count_table_save_seconds"),
            "whole_seconds": wall + base, "peak_rss_mb": d["peak_rss_mb"]}


def stats(values) -> dict:
    values = [float(v) for v in values]
    return {"mean": round(st.mean(values), 2),
            "sd": round(st.stdev(values), 2) if len(values) > 1 else 0.0,
            "values": [round(v, 2) for v in values]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=0.03)
    args = ap.parse_args()

    retrain = {}
    for path in sorted(args.dir.glob("timing.retrain.r*.json")):
        if path.name.endswith(".manifest.json"):
            continue
        r = int(re.search(r"\.r(\d+)\.json$", path.name).group(1))
        manifest = json.loads(path.with_name(path.name.replace(".json", ".manifest.json"))
                              .read_text(encoding="utf-8"))
        retrain[r] = {"core": manifest["elapsed_seconds"] + manifest["vocab_scan_seconds"],
                      "whole": json.loads(path.read_text(encoding="utf-8"))["wall_seconds"]}
    rows: dict[tuple, dict[int, dict]] = {}
    for path in sorted(args.dir.glob("timing.*.json")):
        m = NAME.search(path.name)
        if m:
            rows.setdefault((m.group(1), float(m.group(2)), int(m.group(3))), {})[int(m.group(4))] = chain(path)
    if not retrain or not rows:
        raise SystemExit(f"no complete timing reports in {args.dir}")

    cores = [v["core"] for v in retrain.values()]
    one_speed = (max(cores) - min(cores)) / min(cores) <= args.tolerance
    out = {"note": __doc__.split("\n\n", 2)[2].strip(),
           "repeats_ran_at_one_speed": one_speed,
           "retraining": {"core_seconds": stats(cores),
                          "whole_seconds": stats(v["whole"] for v in retrain.values())},
           "chains": []}
    for (rule, alpha, epochs), by_repeat in sorted(rows.items(), key=lambda kv: (
            ["increment", "cumulative", "replay"].index(kv[0][0]), kv[0][1], kv[0][2])):
        common = sorted(set(by_repeat) & set(retrain))
        block = {"rule": rule, "start_alpha": alpha, "epochs": epochs, "repeats": common}
        for key in next(iter(by_repeat.values())):
            block[key] = stats(by_repeat[r][key] for r in common)
        block["retraining_over_updates_core"] = stats(
            retrain[r]["core"] / by_repeat[r]["core_seconds"] for r in common)
        block["retraining_over_updates_whole"] = stats(
            retrain[r]["whole"] / by_repeat[r]["whole_seconds"] for r in common)
        out["chains"].append(block)
    (args.dir / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    L = ["# Timing session", "",
         f"Repeats ran at one speed: **{one_speed}** (retraining, core: {out['retraining']['core_seconds']['values']}).",
         "", "| rule | rate | epochs | core s | whole s | retraining / core | retraining / whole | peak MB |",
         "|---|---|---|---|---|---|---|---|"]
    show = lambda s: f"{s['mean']:.1f} ± {s['sd']:.1f}"
    for b in out["chains"]:
        L.append(f"| {b['rule']} | {b['start_alpha']} | {b['epochs']} | {show(b['core_seconds'])} | "
                 f"{show(b['whole_seconds'])} | {b['retraining_over_updates_core']['mean']:.2f} | "
                 f"{b['retraining_over_updates_whole']['mean']:.2f} | {b['peak_rss_mb']['mean']:.0f} |")
    L.append(f"| retraining | | | {show(out['retraining']['core_seconds'])} | "
             f"{show(out['retraining']['whole_seconds'])} | | | |")
    (args.dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
