"""Band-specific clitic contrasts with paired intervals (reviewer comment R2.6).

`rev_collect.py` gives the band-weighted contrasts with intervals and the
band-specific point values.  This script adds the interval for each band: a
bootstrap over the probes of that band scored in every model, paired across
models (2,000 draws, seed 0).  Levels are means over all models of the grid
that share the level, as in `rev_collect.py`.  Reads reports/revision/grid_pass,
writes reports/revision/clitic_bands/clitic_bands.json.

    python scripts/rev_clitic_bands.py
"""
import json
from pathlib import Path

import numpy as np

GRID = Path("reports/revision/grid_pass")
OUT = Path("reports/revision/clitic_bands/clitic_bands.json")
CONTRASTS = [
    ("composition", 0, "news", "lexicon"), ("composition", 0, "news", "mixed"),
    ("composition", 0, "mixed", "lexicon"),
    ("architecture", 2, "fasttext_cbow", "cbow"), ("architecture", 2, "sg", "cbow"),
    ("architecture", 2, "fasttext_cbow", "sg"),
    ("arm", 1, "shakl", "noshakl"),
]


def main() -> None:
    models = {}
    for path in sorted(GRID.glob("*.json")):
        if path.name.startswith("_"):
            continue
        r = json.loads(path.read_text())
        models[(r["comp"], r["arm"], r["arch"])] = r
    first = next(iter(models.values()))
    bands = [p["band"] for p in first["variants"]["probes"]]
    matrix = {k: np.array([np.nan if p.get("clitic") is None else p["clitic"]
                           for p in m["variants"]["probes"]], dtype=float)
              for k, m in models.items()}
    complete = ~np.any(np.isnan(np.stack(list(matrix.values()))), axis=0)
    idx = {b: np.array([i for i, x in enumerate(bands) if x == b and complete[i]])
           for b in sorted(set(bands))}
    rng = np.random.default_rng(0)

    def level(position, value, where=None):
        return np.mean([v for k, v in matrix.items() if k[position] == value
                        and (where is None or all(k[p] == x for p, x in where.items()))], axis=0)

    def per_band(vector) -> dict:
        row = {}
        for b, ii in idx.items():
            draws = [vector[rng.choice(ii, size=len(ii))].mean() for _ in range(2000)]
            row[b] = {"difference": round(float(vector[ii].mean()), 4),
                      "ci95": [round(float(np.percentile(draws, 2.5)), 4),
                               round(float(np.percentile(draws, 97.5)), 4)],
                      "probes": int(len(ii))}
        return row

    out = {"schema": "arabemb/clitic-bands/1", "models": len(models), "draws": 2000,
           "probes_per_band": {b: int(len(i)) for b, i in idx.items()}, "contrasts": {}}
    for name, pos, a, b in CONTRASTS:
        out["contrasts"][f"{name}: {a} minus {b}"] = per_band(level(pos, a) - level(pos, b))
    for comp in ("lexicon", "mixed", "news"):
        out["contrasts"][f"arm within {comp}: shakl minus noshakl"] = per_band(
            level(1, "shakl", {0: comp}) - level(1, "noshakl", {0: comp}))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["contrasts"].items():
        print(k, " | ".join(f"{b} {r['difference']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
                             for b, r in v.items()))
    print(out["probes_per_band"])


if __name__ == "__main__":
    main()
