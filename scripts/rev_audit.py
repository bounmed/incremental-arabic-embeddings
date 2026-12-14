#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks that need no training: pairing, fixed anchor sets, test-set overlap.

    rev_audit.py pairing  --a build_rev/news.noshakl.txt --b build_rev/news.shakl.txt \
                          [--independent-b build/news.shakl.txt] --out report.json
    rev_audit.py anchors  --base base.kv --models a.kv b.kv ... --out report.json
    rev_audit.py overlap  --documents eval/classification_labr \
                          --corpora build/*.noshakl.txt --out report.json

``pairing`` verifies the two diacritization arms *after* construction: same
number of lines, and line i of the diacritized file, with its diacritics
removed, equal to line i of the other file.  With ``--independent-b`` it also
measures how far the independently built diacritized arm of the submitted
study was from that paired sample.

``anchors`` verifies that the words used to measure stability are the same
list at every checkpoint, rule and seed, and writes the list.

``overlap`` looks for evaluation documents, or long word sequences of them,
inside the training corpora.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.normalize import PRESETS, RE_DIACRITICS, Normalizer    # noqa: E402


def _h(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=10).digest()


def pairing(args) -> dict:
    strip = Normalizer(PRESETS["noshakl"])
    lines = tok_a = tok_b = mismatched = differing_count = 0
    only_b_tokens = diacritized_tokens = changed_lines = 0
    examples = []
    hashes_b: Counter = Counter()
    with open(args.a, encoding="utf-8") as fa, open(args.b, encoding="utf-8") as fb:
        while True:
            la, lb = fa.readline(), fb.readline()
            if not la and not lb:
                break
            lines += 1
            if not la or not lb:
                mismatched += 1
                continue
            la, lb = la.rstrip("\n"), lb.rstrip("\n")
            ta, tb = la.split(), lb.split()
            tok_a += len(ta)
            tok_b += len(tb)
            if strip(lb) != la:
                mismatched += 1
                if len(examples) < 5:
                    examples.append({"line": lines, "a": la[:200], "b": lb[:200]})
            if len(ta) != len(tb):
                differing_count += 1
            changed_lines += la != lb
            for token in tb:
                bare = RE_DIACRITICS.sub("", token)
                if not bare:
                    only_b_tokens += 1
                elif bare != token:
                    diacritized_tokens += 1
            if args.independent_b:
                hashes_b[_h(lb)] += 1
    report = {
        "a": str(args.a), "b": str(args.b), "lines": lines,
        "tokens_a": tok_a, "tokens_b": tok_b, "token_difference": tok_b - tok_a,
        "lines_where_b_without_diacritics_differs_from_a": mismatched,
        "strictly_paired": mismatched == 0,
        "lines_with_different_token_count": differing_count,
        "tokens_of_b_made_only_of_diacritics": only_b_tokens,
        "lines_carrying_any_diacritic": changed_lines,
        "share_of_lines_carrying_any_diacritic": round(changed_lines / max(1, lines), 4),
        "tokens_of_b_carrying_a_diacritic": diacritized_tokens,
        "share_of_tokens_of_b_carrying_a_diacritic": round(diacritized_tokens / max(1, tok_b), 4),
        "mismatch_examples": examples,
    }
    if args.independent_b:
        old_lines = old_tokens = common = common_tokens = 0
        remaining = Counter(hashes_b)
        with open(args.independent_b, encoding="utf-8") as handle:
            for line in handle:
                line = line.rstrip("\n")
                n = len(line.split())
                old_lines += 1
                old_tokens += n
                key = _h(line)
                if remaining.get(key, 0) > 0:
                    remaining[key] -= 1
                    common += 1
                    common_tokens += n
        report["independent_build_of_b"] = {
            "path": str(args.independent_b), "lines": old_lines, "tokens": old_tokens,
            "lines_also_in_paired_b": common,
            "lines_only_in_independent_build": old_lines - common,
            "lines_only_in_paired_b": lines - common,
            "share_of_independent_tokens_also_in_paired_b":
                round(common_tokens / max(1, old_tokens), 4),
            "share_of_paired_lines_also_in_independent_build":
                round(common / max(1, lines), 4),
        }
    return report


def anchors(args) -> dict:
    from gensim.models import KeyedVectors
    base = KeyedVectors.load(str(args.base), mmap="r")
    top = list(base.index_to_key[: args.n])
    rows = {}
    for path in args.models:
        if not path.exists():
            continue
        kv = KeyedVectors.load(str(path), mmap="r")
        present = [w for w in top if w in kv.key_to_index]
        rows[str(path)] = {
            "vocabulary": len(kv),
            "anchors_present": len(present),
            "anchors_first_in_shared_order": (
                [w for w in base.index_to_key if w in kv.key_to_index][: args.n] == top),
            "same_leading_positions": list(kv.index_to_key[: args.n]) == top,
        }
    listing = args.out.with_suffix(".txt")
    listing.write_text("\n".join(top) + "\n", encoding="utf-8")
    return {"base": str(args.base), "n": args.n, "anchor_list": str(listing),
            "anchor_list_sha256": hashlib.sha256(listing.read_bytes()).hexdigest(),
            "all_models_use_the_same_anchors": all(
                r["anchors_first_in_shared_order"] and r["anchors_present"] == args.n
                for r in rows.values()),
            "models": rows}


def overlap(args) -> dict:
    from arabemb.extrinsic import load_documents
    docs, labels, digest = load_documents(args.documents)
    n = args.ngram
    whole = {_h(" ".join(d)): i for i, d in enumerate(docs)}
    grams: dict[bytes, int] = {}
    for i, d in enumerate(docs):
        for j in range(len(d) - n + 1):
            grams.setdefault(_h(" ".join(d[j:j + n])), i)
    first = {d[j] for d in docs for j in range(max(0, len(d) - n + 1))}
    report = {"documents": len(docs), "sample_sha256": digest, "ngram": n,
              "distinct_ngrams": len(grams), "corpora": {}}
    for corpus in args.corpora:
        hit_docs, hit_whole, hits, lines = set(), set(), 0, 0
        examples = []
        with open(corpus, encoding="utf-8") as handle:
            for line in handle:
                lines += 1
                tokens = line.split()
                if len(tokens) >= 10:
                    i = whole.get(_h(" ".join(tokens)))
                    if i is not None:
                        hit_whole.add(i)
                for j in range(len(tokens) - n + 1):
                    if tokens[j] in first:
                        i = grams.get(_h(" ".join(tokens[j:j + n])))
                        if i is not None:
                            hits += 1
                            if i not in hit_docs and len(examples) < 5:
                                examples.append(" ".join(tokens[j:j + n]))
                            hit_docs.add(i)
        report["corpora"][str(corpus)] = {
            "lines": lines,
            "documents_found_whole_as_a_line": len(hit_whole),
            f"documents_sharing_a_{n}gram": len(hit_docs),
            f"share_of_documents_sharing_a_{n}gram": round(len(hit_docs) / len(docs), 4),
            "shared_ngram_occurrences": hits, "examples": examples}
        print(f"{corpus}: whole documents {len(hit_whole)}, "
              f"documents sharing a {n}-gram {len(hit_docs)}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("pairing")
    p.add_argument("--a", type=Path, required=True, help="undiacritized arm")
    p.add_argument("--b", type=Path, required=True, help="diacritized arm")
    p.add_argument("--independent-b", type=Path, default=None)
    p = sub.add_parser("anchors")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--n", type=int, default=5000)
    p = sub.add_parser("overlap")
    p.add_argument("--documents", type=Path, required=True)
    p.add_argument("--corpora", type=Path, nargs="+", required=True)
    p.add_argument("--ngram", type=int, default=8)
    for parser in sub.choices.values():
        parser.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"pairing": pairing, "anchors": anchors, "overlap": overlap}[args.what](args)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {k: v for k, v in report.items()
             if not isinstance(v, (dict, list)) or k == "independent_build_of_b"}
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
