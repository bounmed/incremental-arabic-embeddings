"""Table 6 on one fixed word list (check of the 'one third' claim).

Table 6 scores version 1 on a different list from the other rows, because
version 1 lacks 344 of the 5,000 most frequent types of the reference. Here
every model is scored on the same list: the reference's top-5,000 types that
version 1 holds, used both as scored words and as candidate neighbours.
Read-only on models; writes reports/revision/fidelity_fixedset/fixedset.json.

    PYTHONPATH=. python scripts/rev_fixedset.py
"""
import json
from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors

from arabemb.drift import neighbours

OUT = Path("reports/revision/fidelity_fixedset/fixedset.json")
REF = "models/retrained_from_scratch.model.kv"
MODELS = {
    "v1_base": "models/lexicon.noshakl.cbow.model.kv",
    "increment": "models_rev/final/chain.cbow.s42.oA.increment.kv",
    "cumulative": "models_rev/final/chain.cbow.s42.oA.cumulative.kv",
    "replay": "models_rev/final/chain.cbow.s42.oA.replay.kv",
    "retrained_seed1": "models/seeds/retrained_from_scratch.seed1.model.kv",
}


def jaccard(a, b, words, k=10):
    A = np.asarray([a[w] for w in words], dtype=np.float64)
    B = np.asarray([b[w] for w in words], dtype=np.float64)
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y))
                          for x, y in zip(neighbours(A, k), neighbours(B, k))]))


def main():
    load = lambda p: KeyedVectors.load(p, mmap="r")
    ref = load(REF)
    kvs = {n: load(p) for n, p in MODELS.items()}
    top = list(ref.index_to_key[:5000])
    fixed = [w for w in top if w in kvs["v1_base"].key_to_index]
    rows = {}
    for n, kv in kvs.items():
        has_all = all(w in kv.key_to_index for w in top)
        rows[n] = {"model": MODELS[n],
                   "jaccard@10_fixed": jaccard(ref, kv, fixed),
                   "jaccard@10_reference_top5000": jaccard(ref, kv, top) if has_all else None}
    lo, hi = rows["v1_base"]["jaccard@10_fixed"], rows["retrained_seed1"]["jaccard@10_fixed"]
    for n in ("increment", "cumulative", "replay"):
        rows[n]["share_of_distance_closed_fixed"] = (rows[n]["jaccard@10_fixed"] - lo) / (hi - lo)
    report = {"schema": "arabemb/fixedset-report/1", "reference": REF, "base_seed": 42,
              "k": 10, "fixed_set_size": len(fixed),
              "fixed_set": "reference top-5000 types present in version 1; "
                           "scored words and candidate neighbours",
              "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
