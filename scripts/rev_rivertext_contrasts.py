#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired bootstrap intervals for the RiverText runs (R2.1), from stored predictions.

For every scored run: end of stream minus base, on both classification tasks.
For the one-pass CBOW run of seed 42: its last version against the gensim
per-increment chain and against the retrained gensim model (LABR).
Also records how many of the reference's 5,000 most frequent types the base
model lacks (quoted in Section 3.4).  Nothing is trained.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.evaluate import load_kv                                  # noqa: E402
from arabemb.extrinsic import classify, load_documents, paired_bootstrap  # noqa: E402

R = Path("reports/revision/rivertext")
RUNS = {"cbow one pass, seed 42": "eval.A.s42.sum", "cbow one pass, seed 1": "eval.A.s1.sum",
        "cbow passes 5-3-3-3, seed 42": "eval.B.s42.sum", "skip-gram one pass, seed 42": "eval.C.s42.sum"}
TASKS = {"classification_labr": Path("eval/classification_labr"),
         "classification_openiti": Path("eval/classification_openiti")}

out = {"schema": "arabemb/rivertext-contrasts/1", "end_minus_base": {}, "against_gensim_labr": {}}
gold = {}
for name, folder in TASKS.items():
    docs, labels, _ = load_documents(folder)
    classes = sorted(set(labels))
    gold[name] = ("".join(str(classes.index(l)) for l in labels), docs, labels)
for label, report in RUNS.items():
    versions = json.loads((R / f"{report}.json").read_text(encoding="utf-8"))["versions"]
    out["end_minus_base"][label] = {
        task: paired_bootstrap(gold[task][0], versions[0]["classification"][task]["predicted"],
                               versions[-1]["classification"][task]["predicted"])
        for task in TASKS}
g, docs, labels = gold["classification_labr"]
last = json.loads((R / "eval.A.s42.sum.json").read_text(encoding="utf-8"))["versions"][-1]
for label, path in {"gensim per-increment chain, seed 42": "models_rev/final/chain.cbow.s42.oA.increment.kv",
                    "gensim retrained": "models/retrained_from_scratch.model.kv"}.items():
    other = classify(load_kv(Path(path)), docs, labels)
    out["against_gensim_labr"][f"rivertext minus {label}"] = paired_bootstrap(
        g, other["predicted"], last["classification"]["classification_labr"]["predicted"])
ref, base = load_kv(Path("models/retrained_from_scratch.model.kv")), load_kv(Path("models/lexicon.noshakl.cbow.model.kv"))
out["reference_top5000_absent_from_base_model"] = sum(
    w not in base.key_to_index for w in ref.index_to_key[:5000])
(R / "contrasts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for section in ("end_minus_base", "against_gensim_labr"):
    for k, v in out[section].items():
        print(k, {t: (x["a"], x["b"], x["difference"], x["ci95"]) for t, x in v.items()} if section == "end_minus_base"
              else (v["a"], v["b"], v["difference"], v["ci95"]))
print("absent", out["reference_top5000_absent_from_base_model"])
