#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig. 1 of the paper, from reports/finish/{chain,seed_variance}.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

STYLES = {
    "per_increment": ("per-increment threshold", "#1f4e79", "o", "-"),
    "cumulative": ("cumulative threshold", "#b8541a", "s", "--"),
    "cumulative_replay": ("cumulative + replay", "#4d7c2a", "^", ":"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finish", type=Path, default=Path("reports/finish"))
    ap.add_argument("--base-vocabulary", type=int, default=114515)
    ap.add_argument("--reference-vocabulary", type=int, default=172927)
    ap.add_argument("--out", type=Path, default=Path("figures/fig_drift.pdf"))
    args = ap.parse_args()

    chain = json.loads((args.finish / "chain.json").read_text(encoding="utf-8"))
    seeds = json.loads((args.finish / "seed_variance.json").read_text(encoding="utf-8"))
    floor = seeds["jaccard_top5000"]
    key = "neighbourhood_jaccard@10_mean"

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.45, 4.1), sharex=True)
    versions = [2, 3, 4]

    top.axhspan(floor["min"], floor["max"], color="0.55", lw=0)
    top.axhline(floor["mean"], color="0.35", lw=0.8)
    top.text(0.86, floor["max"] + 0.004, f"seed floor ({len(seeds['models'])} seeds)",
             va="bottom", ha="left", fontsize=7, color="0.25")
    control = chain.get("control_no_new_text", {}).get("v2", {}).get("drift", {}).get(key)
    if control:
        top.axhline(control, color="0.35", lw=0.8, ls=(0, (1, 2)))
        top.text(0.86, control + 0.004, "update with no new text", va="bottom", ha="left",
                 fontsize=7, color="0.25")
    for name, (label, colour, marker, ls) in STYLES.items():
        if name in chain:
            top.plot(versions, [chain[name][f"v{v}"]["drift"][key] for v in versions],
                     color=colour, marker=marker, ms=4, lw=1.1, ls=ls, label=label)
    top.set_ylabel(r"$\bar{J}_{10}$ vs. previous version")
    top.set_ylim(0.64, 0.96)
    top.legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.36))
    top.set_title("(a) neighbourhood stability", fontsize=8, loc="left")

    xs = [1] + versions
    for name, (label, colour, marker, ls) in STYLES.items():
        if name in chain and name != "cumulative_replay":   # same vocabulary as cumulative
            ys = [args.base_vocabulary] + [chain[name][f"v{v}"]["vocabulary"] for v in versions]
            bottom.plot(xs, [y / 1000 for y in ys], color=colour, marker=marker, ms=4,
                        lw=1.1, ls=ls)
    bottom.axhline(args.reference_vocabulary / 1000, color="0.35", lw=0.8)
    bottom.text(0.86, args.reference_vocabulary / 1000 + 1.2, "retrained from scratch",
                va="bottom", ha="left", fontsize=7, color="0.25")
    bottom.set_ylabel(r"vocabulary ($\times 10^{3}$ types)")
    bottom.set_xlabel("model version")
    bottom.set_xticks(xs)
    bottom.set_xticklabels([f"v{x}" for x in xs])
    bottom.set_xlim(0.8, 4.2)
    bottom.set_ylim(105, 182)
    bottom.set_title("(b) vocabulary", fontsize=8, loc="left")
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=0.6, length=3)
        ax.grid(axis="y", lw=0.3, color="0.85")
    fig.subplots_adjust(left=0.17, right=0.97, top=0.94, bottom=0.10, hspace=0.28)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=200)
    print(args.out)


if __name__ == "__main__":
    main()
