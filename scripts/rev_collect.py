#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collate the revision runs into summary.json and a readable summary.md.

Reads whatever exists under reports/revision/ -- a partial run gives a partial
summary -- and never recomputes a model-level number: every figure is an
aggregate of the per-job reports, so it can be traced back to one file.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.extrinsic import paired_bootstrap                   # noqa: E402

J = "neighbourhood_jaccard@10_mean"
COS = "aligned_cosine_mean"


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def stats(values) -> dict | None:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return None
    return {"mean": round(float(v.mean()), 4),
            "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4), "n": int(len(v))}


def dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def labr_of(report):
    cls = report.get("classification") or {}
    return next(iter(cls.values()), None) if cls else None


def show(s, digits=3) -> str:
    if not s:
        return "-"
    if s.get("sd") is None:
        return f"{s['mean']:.{digits}f}"
    return f"{s['mean']:.{digits}f} ± {s['sd']:.{digits}f}"


# --------------------------------------------------------------------------- #
def chains_section(reports: list[dict], tokens_of: dict) -> dict:
    groups = defaultdict(list)
    for r in reports:
        study = dig(r, "meta", "study") or "matrix"
        if study not in ("matrix", "sweep") or not r["updates"]:
            continue
        s = r["schedule"]
        key = (study, r.get("architecture"), dig(r, "meta", "order") or "?", r["rule"],
               s["start_alpha"], s["epochs"])
        groups[key].append(r)
    rows = []
    for (study, arch, order, rule, alpha, epochs), items in sorted(groups.items(), key=str):
        ups = [r["updates"] for r in items]
        n_up = min(len(u) for u in ups)
        effort = []
        for r in items:
            total = 0
            for u in r["updates"]:
                total += r["schedule"]["epochs"] * (
                    tokens_of.get(u["increment"], 0)
                    + (u["bookkeeping"].get("replay_tokens") or 0))
            effort.append(total / 1e6)
        fid = [r.get("fidelity") or {} for r in items]
        rows.append({
            "study": study, "architecture": arch, "order": order, "rule": rule,
            "start_alpha": alpha, "epochs": epochs,
            "seeds": sorted(r["base_seed"] for r in items),
            "vocabulary": [stats(u[i]["vocabulary"] for u in ups) for i in range(n_up)],
            "stability_vs_previous": [
                stats(dig(u[i], "stability_vs_previous", J) for u in ups) for i in range(n_up)],
            "cosine_vs_previous": [
                stats(dig(u[i], "stability_vs_previous", COS) for u in ups) for i in range(n_up)],
            "stability_vs_base": [
                stats(dig(u[i], "stability_vs_base", J) for u in ups) for i in range(n_up)],
            "trained_token_epochs_millions": stats(effort),
            "train_seconds_total": stats(sum(x["train_seconds"] for x in u) for u in ups),
            "bookkeeping_seconds_total": stats(sum(x["bookkeeping_seconds"] for x in u) for u in ups),
            "recall": stats(f.get("recall") for f in fid),
            "fidelity_top5000": stats(f.get("top5000_jaccard@10") for f in fid),
            "fidelity_top5000_other_reference": stats(
                dig(r, "fidelity_other_reference", "top5000_jaccard@10") for r in items),
            "kept_words": stats(dig(f, "kept_words", "jaccard@10_mean") for f in fid),
            "recovered_words": stats(dig(f, "recovered_words", "jaccard@10_mean") for f in fid),
            "recovered_if_untrained": stats(
                dig(f, "recovered_words_if_untrained", "jaccard@10_mean") for f in fid),
            "recovered_less_trained_half": stats(
                dig(f, "recovered_words_less_trained_half", "jaccard@10_mean") for f in fid),
            "recovered_more_trained_half": stats(
                dig(f, "recovered_words_more_trained_half", "jaccard@10_mean") for f in fid),
            "recovered_cosine_with_initial_vector_median": stats(
                dig(f, "movement_of_recovered_words", "cosine_with_initial_vector", "median")
                for f in fid),
            "recovered_norm_over_initial_norm_median": stats(
                dig(f, "movement_of_recovered_words", "norm_over_initial_norm", "median")
                for f in fid),
            "increment_rule_newcomers_cosine_with_initial_vector_median": stats(
                dig(f, "movement_of_words_admitted_by_the_increment_rule",
                    "cosine_with_initial_vector", "median") for f in fid),
            "recovered_trained_occurrences_median": stats(
                dig(f, "recovered_trained_occurrences", "median") for f in fid),
            "macro_f1": stats((labr_of(r) or {}).get("macro_f1_mean") for r in items),
            "vocabulary_matches_counting": all(
                r.get("vocabulary_matches_counting", True) for r in items),
            "anchors_fixed": all(u.get("anchors_are_base_top5000", True)
                                 for r in items for u in r["updates"]),
        })
    return {"rows": rows}


def references_section(reports: list[dict]) -> dict:
    out = defaultdict(list)
    for r in reports:
        study = dig(r, "meta", "study")
        if study in ("no_update", "retrained_other_seed", "retrained"):
            f = r.get("fidelity") or {}
            out[f"{study}.{r.get('architecture')}"].append({
                "tag": r["tag"], "order": dig(r, "meta", "order"), "seed": r.get("base_seed"),
                "recall": f.get("recall"), "fidelity_top5000": f.get("top5000_jaccard@10"),
                "kept_words": dig(f, "kept_words", "jaccard@10_mean"),
                "recovered_words": dig(f, "recovered_words", "jaccard@10_mean"),
                "macro_f1": (labr_of(r) or {}).get("macro_f1_mean")})
    return dict(out)


def controls_section(reports: list[dict]) -> dict:
    out = {}
    by_arch = defaultdict(list)
    for r in reports:
        if dig(r, "meta", "study") == "control_old_text" and r["updates"]:
            by_arch[r.get("architecture")].append(r)
    base_f1 = {(r.get("architecture"), r.get("base_seed")): (labr_of(r) or {}).get("macro_f1_mean")
               for r in reports if dig(r, "meta", "study") == "no_update"}
    for arch, items in by_arch.items():
        out[arch] = {
            "runs": len(items),
            "jaccard": stats(dig(r["updates"][0], "stability_vs_previous", J) for r in items),
            "cosine": stats(dig(r["updates"][0], "stability_vs_previous", COS) for r in items),
            "by_third": {str(k): stats(dig(r["updates"][0], "stability_vs_previous", J)
                                        for r in items if dig(r, "meta", "third") == k)
                         for k in sorted({dig(r, "meta", "third") for r in items})},
            "by_seed": {str(s): stats(dig(r["updates"][0], "stability_vs_previous", J)
                                       for r in items if r.get("base_seed") == s)
                        for s in sorted({r.get("base_seed") for r in items})},
            "macro_f1_change_vs_base": stats(
                (labr_of(r) or {}).get("macro_f1_mean") - base_f1[(arch, r.get("base_seed"))]
                for r in items
                if labr_of(r) and base_f1.get((arch, r.get("base_seed"))) is not None),
        }
    return out


def labr_pairs(reports: list[dict]) -> dict:
    """Paired document bootstrap between rules, seed by seed (order A)."""
    index = {}
    for r in reports:
        c = labr_of(r)
        if not c or "predicted" not in c:
            continue
        study = dig(r, "meta", "study") or "matrix"
        s = r["schedule"]
        if study == "matrix" and dig(r, "meta", "order") in ("A", None) \
                and (s["start_alpha"], s["epochs"]) == (0.005, 3):
            index[(r.get("architecture"), r.get("base_seed"), r["rule"])] = c
        elif study == "no_update":
            index[(r.get("architecture"), r.get("base_seed"), "no_update")] = c
        elif study == "retrained":
            index[(r.get("architecture"), "ref", "retrained")] = c
    contrasts = [("no_update", "increment"), ("increment", "cumulative"),
                 ("cumulative", "replay"), ("replay_random", "replay"),
                 ("increment", "retrained"), ("replay", "retrained")]
    out = {}
    for arch in sorted({k[0] for k in index}, key=str):
        seeds = sorted({k[1] for k in index if k[0] == arch and k[1] != "ref"}, key=str)
        for a, b in contrasts:
            rows = []
            for seed in seeds:
                ca = index.get((arch, seed, a))
                cb = index.get((arch, "ref" if b == "retrained" else seed, b))
                if ca and cb and ca["gold"] == cb["gold"]:
                    rows.append({"seed": seed, **paired_bootstrap(ca["gold"], ca["predicted"],
                                                                  cb["predicted"])})
            if rows:
                out[f"{arch}: {b} minus {a}"] = {
                    "per_seed": rows,
                    "mean_difference": round(float(np.mean([r["difference"] for r in rows])), 4),
                    "seeds_with_interval_above_zero": sum(r["ci95"][0] > 0 for r in rows),
                    "seeds_with_interval_below_zero": sum(r["ci95"][1] < 0 for r in rows),
                    "seeds": len(rows)}
    return out


def timing_section(folder: Path) -> dict:
    rules = defaultdict(list)
    retrain = []
    for path in sorted(folder.glob("timing.*.json")):
        r = load(path)
        if not r or path.name.endswith(".manifest.json"):
            continue
        if ".retrain." in path.name:
            m = load(path.with_name(path.name.replace(".json", ".manifest.json"))) or {}
            retrain.append({"wall": r["wall_seconds"], "peak_rss_mb": r["peak_rss_mb"],
                            "train": m.get("elapsed_seconds"),
                            "vocabulary_scan": m.get("vocab_scan_seconds")})
        elif "updates" in r:
            rules[r["rule"]].append(r)
    out = {"rules": {}, "retrain": None}
    for rule, items in rules.items():
        n = min(len(r["updates"]) for r in items)
        per_update = [{
            "train_seconds": stats(r["updates"][i]["train_seconds"] for r in items),
            "bookkeeping_seconds": stats(r["updates"][i]["bookkeeping_seconds"] for r in items),
            "wall_seconds": stats(r["updates"][i]["wall_seconds"] for r in items),
            "replay_tokens": dig(items[0]["updates"][i], "bookkeeping", "replay_tokens"),
            "replay_bytes": dig(items[0]["updates"][i], "bookkeeping", "replay_bytes"),
            "count_table_bytes": dig(items[0]["updates"][i], "bookkeeping", "pending_bytes"),
        } for i in range(n)]
        out["rules"][rule] = {
            "repeats": len(items), "per_update": per_update,
            "train_seconds_chain": stats(sum(u["train_seconds"] for u in r["updates"]) for r in items),
            "bookkeeping_seconds_chain": stats(
                sum(u["bookkeeping_seconds"] for u in r["updates"]) for r in items),
            "train_plus_bookkeeping_chain": stats(
                sum(u["train_seconds"] + u["bookkeeping_seconds"] for u in r["updates"])
                for r in items),
            "wall_seconds_chain": stats(sum(u["wall_seconds"] for u in r["updates"]) for r in items),
            "peak_rss_mb": stats(r["peak_rss_mb"] for r in items),
            "one_off_base_count_table": {
                "seconds": stats(dig(r, "base_count_table", "seconds") for r in items),
                "bytes": dig(items[0], "base_count_table", "bytes"),
                "types": dig(items[0], "base_count_table", "types")},
        }
    if retrain:
        out["retrain"] = {
            "repeats": len(retrain),
            "train_seconds": stats(r["train"] for r in retrain),
            "vocabulary_scan_seconds": stats(r["vocabulary_scan"] for r in retrain),
            "wall_seconds": stats(r["wall"] for r in retrain),
            "peak_rss_mb": stats(r["peak_rss_mb"] for r in retrain)}
        full = [r["train"] + r["vocabulary_scan"] for r in retrain
                if r["train"] is not None and r["vocabulary_scan"] is not None]
        if full:
            out["retrain"]["scan_plus_train_seconds"] = stats(full)
            mean_retrain = float(np.mean(full))
            base = dig(out, "rules", "increment", "train_plus_bookkeeping_chain", "mean")
            for rule, block in out["rules"].items():
                mine = block["train_plus_bookkeeping_chain"]["mean"]
                block["retraining_over_this_chain"] = round(mean_retrain / mine, 2)
                if base:
                    block["cost_relative_to_increment_rule"] = round(mine / base, 2)
            if base:
                out["retrain"]["cost_relative_to_increment_rule"] = round(mean_retrain / base, 2)
            out["definition"] = (
                "chain = three updates, bookkeeping (vocabulary scan, count table, replay "
                "retrieval) + training; retraining = vocabulary scan + training on the union. "
                "Loading and saving models, the one-off count table of the base, and all "
                "measurements are excluded from both.")
    return out


# --------------------------------------------------------------------------- #
def grid_section(folder: Path, probes: dict | None) -> dict:
    models = {}
    for path in sorted(folder.glob("*.json")):
        if path.name.startswith("_"):
            continue
        r = load(path)
        if r:
            models[(r["comp"], r["arm"], r["arch"])] = r
    if not models:
        return {}
    out = {"models": len(models)}
    rng = np.random.default_rng(0)

    # ---- clitic variants: band-weighted, intervals over probes ------------
    first = next(iter(models.values()))
    if probes and "variants" in first:
        rows = first["variants"]["probes"]
        bands = [p["band"] for p in rows]
        names = sorted(set(bands))
        cand = {b: dig(probes, "bands_meta", b, "candidates") or 1 for b in names}
        weight = {b: cand[b] / sum(cand.values()) for b in names}
        matrix = {k: np.array([p.get("clitic", np.nan) if p.get("clitic") is not None
                               else np.nan for p in m["variants"]["probes"]], dtype=float)
                  for k, m in models.items()}
        complete = ~np.any(np.isnan(np.stack(list(matrix.values()))), axis=0)
        idx = {b: np.array([i for i, x in enumerate(bands) if x == b and complete[i]])
               for b in names}

        def estimate(vector, picks=None) -> float:
            return float(sum(weight[b] * vector[(picks or idx)[b]].mean()
                             for b in names if len(idx[b])))

        def interval(vector) -> dict:
            draws = []
            for _ in range(2000):
                picks = {b: rng.choice(idx[b], size=len(idx[b])) for b in names if len(idx[b])}
                draws.append(sum(weight[b] * vector[picks[b]].mean() for b in picks))
            return {"weighted": round(estimate(vector), 4),
                    "unweighted": round(float(np.concatenate(
                        [vector[idx[b]] for b in names if len(idx[b])]).mean()), 4),
                    "ci95": [round(float(np.percentile(draws, 2.5)), 4),
                             round(float(np.percentile(draws, 97.5)), 4)],
                    "by_band": {b: round(float(vector[idx[b]].mean()), 4)
                                for b in names if len(idx[b])}}

        def level(position, value, where=None) -> np.ndarray:
            chosen = [v for k, v in matrix.items() if k[position] == value
                      and (where is None or all(k[p] == x for p, x in where.items()))]
            return np.mean(chosen, axis=0) if chosen else None

        cl = {"band_weights": {b: round(w, 4) for b, w in weight.items()},
              "probes_scored_in_every_model": int(complete.sum()), "probes": len(bands),
              "per_model": {".".join(k): interval(v) for k, v in matrix.items()},
              "levels": {}, "contrasts": {}, "arm_within_composition": {},
              "arm_within_architecture": {}}
        factors = {"composition": 0, "arm": 1, "architecture": 2}
        for name, pos in factors.items():
            for value in sorted({k[pos] for k in matrix}):
                cl["levels"][f"{name}={value}"] = interval(level(pos, value))
            values = sorted({k[pos] for k in matrix})
            for i, a in enumerate(values):
                for b in values[i + 1:]:
                    cl["contrasts"][f"{name}: {b} minus {a}"] = interval(
                        level(pos, b) - level(pos, a))
        arms = sorted({k[1] for k in matrix})
        if len(arms) == 2:
            for comp in sorted({k[0] for k in matrix}):
                a, b = (level(1, arm, {0: comp}) for arm in arms)
                if a is not None and b is not None:
                    cl["arm_within_composition"][f"{comp}: {arms[1]} minus {arms[0]}"] = \
                        interval(b - a)
            for arch in sorted({k[2] for k in matrix}):
                a, b = (level(1, arm, {2: arch}) for arm in arms)
                if a is not None and b is not None:
                    cl["arm_within_architecture"][f"{arch}: {arms[1]} minus {arms[0]}"] = \
                        interval(b - a)
            comps = sorted({k[0] for k in matrix})
            for i, c1 in enumerate(comps):     # does the arm effect differ between corpora?
                for c2 in comps[i + 1:]:
                    d1 = level(1, arms[1], {0: c1}) - level(1, arms[0], {0: c1})
                    d2 = level(1, arms[1], {0: c2}) - level(1, arms[0], {0: c2})
                    cl["contrasts"][f"interaction: arm effect in {c2} minus in {c1}"] = \
                        interval(d2 - d1)
        # the diacritized spelling of the probes, diacritized arm only
        marked = {}
        for k, m in models.items():
            got = [p["diacritized_spelling"] for p in m["variants"]["probes"]
                   if p.get("diacritized_spelling")]
            if got:
                marked[".".join(k)] = {
                    "probes_with_a_diacritized_spelling": len(got),
                    "orthographic": round(float(np.mean([g["orthographic"] for g in got])), 4),
                    "same_word_other_diacritics": round(float(np.mean(
                        [g["same_word_other_diacritics"] for g in got])), 4),
                    "clitic_variant_of_another_form": round(float(np.mean(
                        [g["clitic_variant_of_another_form"] for g in got])), 4)}
        cl["diacritized_spelling_of_probes"] = marked
        out["clitic_variants"] = cl

    # ---- synonyms on the shared pairs -------------------------------------
    syn = {}
    for k, m in models.items():
        for stem, block in (m.get("synonyms") or {}).items():
            syn.setdefault(stem, {})[k] = block
    for stem, per in syn.items():
        items = {k: np.array(b["auc_items"]) for k, b in per.items()}
        n = len(next(iter(items.values())))

        def boot(vector) -> list:
            draws = [vector[rng.integers(0, n, n)].mean() for _ in range(2000)]
            return [round(float(np.percentile(draws, 2.5)), 4),
                    round(float(np.percentile(draws, 97.5)), 4)]
        block = {"shared_pairs": n,
                 "per_model": {".".join(k): round(float(v.mean()), 4) for k, v in items.items()},
                 "ties": sum(b["ties"] for b in per.values()),
                 "pairs_resolving_to_one_type": {".".join(k): b["pairs_resolving_to_one_type"]
                                                 for k, b in per.items()
                                                 if b["pairs_resolving_to_one_type"]},
                 "levels": {}, "contrasts": {}}
        for name, pos in (("composition", 0), ("arm", 1), ("architecture", 2)):
            values = sorted({k[pos] for k in items})
            means = {v: np.mean([x for k, x in items.items() if k[pos] == v], axis=0)
                     for v in values}
            for v in values:
                block["levels"][f"{name}={v}"] = {"auc": round(float(means[v].mean()), 4),
                                                  "ci95": boot(means[v])}
            for i, a in enumerate(values):
                for b in values[i + 1:]:
                    diff = means[b] - means[a]
                    block["contrasts"][f"{name}: {b} minus {a}"] = {
                        "difference": round(float(diff.mean()), 4), "ci95": boot(diff)}
        out.setdefault("synonyms", {})[stem] = block

    # ---- classification: own and shared vocabulary ------------------------
    cls = {}
    for k, m in models.items():
        for name, block in (m.get("classification") or {}).items():
            cls.setdefault(name, {})[k] = block
    for name, per in cls.items():
        block = {"per_model": {".".join(k): {
            "own_vocabulary": b["own_vocabulary"]["macro_f1_mean"],
            "shared_vocabulary": b["shared_vocabulary"]["macro_f1_mean"],
            "token_coverage_own": b["own_vocabulary"]["token_coverage"],
            "token_coverage_shared": b["shared_vocabulary"]["token_coverage"],
            "fold_sd": b["own_vocabulary"]["macro_f1_std"]} for k, b in per.items()},
            "levels": {}, "paired_arm_difference": {}, "paired_composition_difference": {}}
        for fname, pos in (("composition", 0), ("arm", 1), ("architecture", 2)):
            for v in sorted({k[pos] for k in per}):
                block["levels"][f"{fname}={v}"] = {
                    which: round(float(np.mean([b[which]["macro_f1_mean"]
                                                for k, b in per.items() if k[pos] == v])), 4)
                    for which in ("own_vocabulary", "shared_vocabulary")}
        arms = sorted({k[1] for k in per})
        comps = sorted({k[0] for k in per})
        for which in ("own_vocabulary", "shared_vocabulary"):
            if len(arms) == 2:
                for (c, _, a) in sorted({(k[0], None, k[2]) for k in per}):
                    x, y = per.get((c, arms[0], a)), per.get((c, arms[1], a))
                    if x and y:
                        block["paired_arm_difference"][f"{which} {c}.{a}: {arms[1]} minus {arms[0]}"] = \
                            paired_bootstrap(x[which]["gold"], x[which]["predicted"],
                                             y[which]["predicted"])
            for i, c1 in enumerate(comps):
                for c2 in comps[i + 1:]:
                    for (arm, a) in sorted({(k[1], k[2]) for k in per}):
                        x, y = per.get((c1, arm, a)), per.get((c2, arm, a))
                        if x and y:
                            block["paired_composition_difference"][
                                f"{which} {arm}.{a}: {c2} minus {c1}"] = paired_bootstrap(
                                x[which]["gold"], x[which]["predicted"], y[which]["predicted"])
        out.setdefault("classification", {})[name] = block
    return out


def draws_section(revision: Path, build_rev: Path | None = None) -> dict:
    cells = defaultdict(dict)
    corpus_of = {}          # (comp, arm, draw) -> sha256 of the training corpus
    if build_rev is not None:
        for draw, folder in [("draw0", build_rev)] + [
                (p.name, p) for p in sorted(build_rev.glob("draw*")) if p.is_dir()]:
            for path in sorted(folder.glob("*akl.txt.manifest.json")):
                comp, arm = path.name.split(".")[:2]
                corpus_of[(comp, arm, draw)] = (load(path) or {}).get("output_sha256")
    folders = [("draw0", revision / "eval_grid")] + [
        (p.name.replace("eval_", ""), p) for p in sorted(revision.glob("eval_draw*"))]
    for draw, folder in folders:
        for path in sorted(folder.glob("*.cbow.json")):
            r = load(path)
            if not r or "comp" not in r:
                continue
            cells[(r["comp"], r["arm"])][draw] = {
                "vocabulary": r.get("vocabulary_size"),
                "macro_f1": next((v.get("macro_f1_mean")
                                  for v in (r.get("classification") or {}).values()), None),
                "synonym_auc": next((v.get("auc") for v in (r.get("synonyms") or {}).values()), None),
                "clitic_rate": dig(r, "variants", "all", "clitic")}
    out = {}
    for (comp, arm), draws in sorted(cells.items()):
        if len(draws) < 2:
            continue
        out[f"{comp}.{arm}.cbow"] = {
            "draws": sorted(draws),
            "distinct_corpora": len({corpus_of.get((comp, arm, d), d) for d in draws}),
            **{metric: stats(d[metric] for d in draws.values())
               for metric in ("vocabulary", "macro_f1", "synonym_auc", "clitic_rate")}}
    return out


# --------------------------------------------------------------------------- #
def markdown(s: dict) -> str:
    L = ["# Revision runs: summary", "",
         "Every number is an aggregate of the per-job reports in this folder; "
         "`summary.json` has the full detail.", ""]
    if s.get("pairing"):
        L += ["## Pairing of the diacritization arms (R1.5)", "",
              "| corpus | sentences | strictly paired | tokens bare / diacritized | "
              "diacritic-only tokens | filter would drop | duplicate only when bare | "
              "old diacritized arm: tokens shared |", "|---|---|---|---|---|---|---|---|"]
        for c, p in s["pairing"].items():
            a, b = p.get("audit") or {}, p.get("build") or {}
            o = a.get("independent_build_of_b") or {}
            L.append(f"| {c} | {a.get('lines', '-'):,} | {a.get('strictly_paired')} | "
                     f"{a.get('tokens_a', 0):,} / {a.get('tokens_b', 0):,} | "
                     f"{a.get('tokens_of_b_made_only_of_diacritics', '-')} | "
                     f"{b.get('sentences_secondary_filter_would_drop', '-')} | "
                     f"{b.get('duplicates_differing_only_in_secondary', '-')} | "
                     f"{o.get('share_of_independent_tokens_also_in_paired_b', '-')} |")
        L.append("")
    if s.get("streams"):
        L += ["## What each rule admits (R1.4)", "",
              "| order | update | increment rule | cumulative rule | of which only cumulative "
              "| increment rule catches up | gap |", "|---|---|---|---|---|---|---|"]
        for name, order in s["streams"]["orders"].items():
            for v in order["admission"]:
                c = v["cumulative"]
                L.append(f"| {name} ({order['stream']} {order['sequence']}) | {v['update']} | "
                         f"{v['per_increment']['admitted']:,} | {c['admitted']:,} | "
                         f"{c['admitted_only_by_cumulative_count']:,} | "
                         f"{v['per_increment_catches_up_on_earlier_cumulative_only']:,} | "
                         f"{v['gap_cumulative_minus_per_increment']:,} |")
        L.append("")
    t = s.get("timing") or {}
    if t.get("rules"):
        L += ["## Timings on one machine (R1.1)", "",
              "| protocol | bookkeeping s | training s | total s | relative to increment rule "
              "| retraining / this | peak memory MB |", "|---|---|---|---|---|---|---|"]
        for rule, b in t["rules"].items():
            L.append(f"| {rule} | {show(b['bookkeeping_seconds_chain'], 1)} | "
                     f"{show(b['train_seconds_chain'], 1)} | "
                     f"{show(b['train_plus_bookkeeping_chain'], 1)} | "
                     f"{b.get('cost_relative_to_increment_rule', '-')} | "
                     f"{b.get('retraining_over_this_chain', '-')} | {show(b['peak_rss_mb'], 0)} |")
        if t.get("retrain"):
            r = t["retrain"]
            L.append(f"| retraining | {show(r['vocabulary_scan_seconds'], 1)} (scan) | "
                     f"{show(r['train_seconds'], 1)} | "
                     f"{show(r['scan_plus_train_seconds'], 1) if r.get('scan_plus_train_seconds') else '-'} | "
                     f"{r.get('cost_relative_to_increment_rule', '-')} | 1 | "
                     f"{show(r['peak_rss_mb'], 0)} |")
        L += ["", t.get("definition", ""), ""]
    rows = dig(s, "chains", "rows") or []
    for study, title in (("matrix", "Chains across seeds and stream orders (R2.2)"),
                         ("sweep", "Update schedule sweep (R2.2)")):
        sel = [r for r in rows if r["study"] == study]
        if not sel:
            continue
        L += [f"## {title}", "",
              "| model | order | rule | rate | epochs | seeds | stability, last update | "
              "vs base at end | recall | fidelity | kept | recovered | if untrained | "
              "macro-F1 | M token-epochs |", "|" + "---|" * 15]
        for r in sel:
            L.append(
                f"| {r['architecture']} | {r['order']} | {r['rule']} | {r['start_alpha']} | "
                f"{r['epochs']} | {len(r['seeds'])} | {show(r['stability_vs_previous'][-1])} | "
                f"{show(r['stability_vs_base'][-1])} | {show(r['recall'])} | "
                f"{show(r['fidelity_top5000'])} | {show(r['kept_words'])} | "
                f"{show(r['recovered_words'])} | {show(r['recovered_if_untrained'], 4)} | "
                f"{show(r['macro_f1'])} | {show(r['trained_token_epochs_millions'], 1)} |")
        L.append("")
    if s.get("controls"):
        L += ["## Updates on old text only (R2.3)", ""]
        for arch, c in s["controls"].items():
            L.append(f"- {arch}: {c['runs']} runs, Jaccard {show(c['jaccard'])} "
                     f"(min {c['jaccard']['min']}, max {c['jaccard']['max']}), "
                     f"cosine {show(c['cosine'], 4)}")
        L.append("")
    if s.get("classification_pairs"):
        L += ["## Sentiment task, paired over documents (R2.4)", "",
              "| contrast | mean difference | seeds | interval above zero | below zero |",
              "|---|---|---|---|---|"]
        for name, b in s["classification_pairs"].items():
            L.append(f"| {name} | {b['mean_difference']:+.4f} | {b['seeds']} | "
                     f"{b['seeds_with_interval_above_zero']} | {b['seeds_with_interval_below_zero']} |")
        L.append("")
    cl = dig(s, "grid", "clitic_variants")
    if cl:
        L += ["## Clitic variants, band-weighted with intervals (R2.6)", "",
              f"Weights: {cl['band_weights']}; {cl['probes_scored_in_every_model']} of "
              f"{cl['probes']} probes scored in every model.", "",
              "| quantity | weighted | 95% interval | unweighted |", "|---|---|---|---|"]
        for group in ("levels", "contrasts", "arm_within_composition", "arm_within_architecture"):
            for name, v in cl[group].items():
                L.append(f"| {name} | {v['weighted']:+.4f} | {v['ci95']} | {v['unweighted']:+.4f} |")
        L.append("")
    if s.get("draws"):
        L += ["## Corpus draws, CBOW cells (R2.5)", "",
              "| cell | draws | distinct corpora | vocabulary | macro-F1 | synonym AUC | clitic rate |",
              "|---|---|---|---|---|---|---|"]
        for cell, d in s["draws"].items():
            L.append(f"| {cell} | {len(d['draws'])} | {d.get('distinct_corpora', '-')} | "
                     f"{show(d['vocabulary'], 0)} | "
                     f"{show(d['macro_f1'])} | {show(d['synonym_auc'])} | {show(d['clitic_rate'])} |")
        if any(d.get("distinct_corpora") == 1 for d in s["draws"].values()):
            L += ["", "A cell with one distinct corpus: the source pool is smaller than the token "
                  "budget, so every draw takes the whole pool and the corpora are byte-identical. "
                  "Its spread is the effect of the training seed only (draw k is trained with seed k; "
                  "the first row of each cell is seed 42)."]
        L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--revision", type=Path, default=Path("reports/revision"))
    ap.add_argument("--build-rev", type=Path, default=Path("build_rev"))
    ap.add_argument("--finish", type=Path, default=Path("reports/finish"))
    ap.add_argument("--probes", type=Path, default=Path("eval_rev/probes.json"))
    args = ap.parse_args()
    rev = args.revision

    summary = {"schema": "arabemb/revision-summary/1"}
    pairing = {}
    for path in sorted((rev / "audit").glob("pairing.*.json")):
        name = path.name[len("pairing."):-len(".json")]
        manifest = load(args.build_rev / f"{name}.noshakl.txt.manifest.json") or {}
        pairing[name] = {"audit": load(path), "build": manifest.get("pairing")}
    summary["pairing"] = pairing
    summary["anchors"] = {k: v for k, v in (load(rev / "audit" / "anchors.json") or {}).items()
                          if k != "models"}
    summary["test_set_overlap"] = load(rev / "audit" / "overlap.json")
    streams = load(args.build_rev / "streams.json")
    summary["streams"] = streams
    tokens_of = {}
    if streams:
        for block in ("increments", "controls"):
            for item in streams[block].values():
                tokens_of[item["path"]] = item["tokens"]
    summary["timing"] = timing_section(rev / "timing")
    reports = [r for r in (load(p) for p in sorted((rev / "chains").glob("*.json"))) if r]
    summary["chain_reports"] = len(reports)
    summary["chains"] = chains_section(reports, tokens_of)
    summary["references"] = references_section(reports)
    summary["controls"] = controls_section(reports)
    summary["classification_pairs"] = labr_pairs(reports)
    summary["seed_floor"] = {
        "cbow": dig(load(args.finish / "seed_variance.json") or {}, "jaccard_top5000"),
        "sg": dig(load(rev / "sg_seed_variance.json") or {}, "jaccard_top5000")}
    summary["grid"] = grid_section(rev / "grid_pass", load(args.probes))
    summary["draws"] = draws_section(rev, args.build_rev)
    summary["corpus_stats"] = load(rev / "corpus_stats.json")

    (rev / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (rev / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(f"wrote {rev / 'summary.json'} and {rev / 'summary.md'} "
          f"({len(reports)} chain reports)")


if __name__ == "__main__":
    main()
