#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download public Arabic evaluation sets and convert them for eval_all.py.

Nothing here is trained on: all three sources are disjoint from the corpora in
configs/.  Each source is independent -- a failed download is reported and the
others still run.  Every file written is recorded, with its URL and SHA-256,
in eval/SOURCES.json so the evaluation data is as traceable as the corpora.

  similarity_multisimlex.tsv Multi-SimLex, Arabic, 1,888 pairs (Vulic et al., 2020)
  classification_labr/       LABR book reviews, balanced pos/neg sample
                             (Aly & Atiya, 2013)
  analogy_*.txt, synonyms_*.tsv, similarity_allahim*.tsv
                             whatever analogy / synonym / similarity files are found in
                             the repository of Allahim & Cherif (2024), the
                             study this paper replicates under size control

Words are passed through the same normaliser as the corpus (preset
``noshakl``), so a benchmark form and a corpus token are comparable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.normalize import PRESETS, Normalizer   # noqa: E402

# SemEval-2017 Task 2 was removed: its word-similarity data covers English,
# Farsi, German, Italian and Spanish -- there is no Arabic set in it.
MULTISIMLEX = ("https://multisimlex.com/data/translation.csv",
               "https://multisimlex.com/data/scores.csv")
# If the site cannot be reached, download the two files in a browser and put
# them here; they are used in preference to the network.
MULTISIMLEX_LOCAL = ("_raw/multisimlex/translation.csv", "_raw/multisimlex/scores.csv")
LABR = "https://raw.githubusercontent.com/mohamedadaly/LABR/master/data/reviews.tsv"
ALLAHIM = "https://github.com/AzzahAllahim/ArabicWordEmbedding.git"

NORM = Normalizer(PRESETS["noshakl"])
ARABIC = re.compile(r"^[ء-ي]+$")
NUMBER = re.compile(r"^-?\d+(?:[.,]\d+)?$")


def word(text: str) -> str:
    return NORM(text.strip())


def fetch(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "arabemb-eval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def record(log: dict, name: str, path: Path, url: str, **extra) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    log[name] = {"file": str(path), "url": url, "sha256": digest, **extra}
    print(f"  ok  {name}: {extra}")


def write_pairs(path: Path, rows: list[tuple[str, str, float]]) -> None:
    path.write_text("".join(f"{a}\t{b}\t{s:.4f}\n" for a, b, s in rows), encoding="utf-8")


# --------------------------------------------------------------------------- #
def multisimlex(out: Path, log: dict) -> None:
    def table(url, local):
        local = out / local
        raw = local.read_bytes() if local.exists() else fetch(url)
        return list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    trans = table(MULTISIMLEX[0], MULTISIMLEX_LOCAL[0])
    scores = table(MULTISIMLEX[1], MULTISIMLEX_LOCAL[1])
    t_cols = [i for i, h in enumerate(trans[0]) if h.strip().upper().startswith("ARA")]
    s_cols = [i for i, h in enumerate(scores[0]) if h.strip().upper().startswith("ARA")]
    if len(t_cols) != 2 or len(s_cols) != 1:
        raise ValueError(f"unexpected headers: {trans[0]} / {scores[0]}")
    by_id = {r[0]: float(r[s_cols[0]]) for r in scores[1:] if r and r[s_cols[0]].strip()}
    rows, multiword = [], 0
    for r in trans[1:]:
        if not r or r[0] not in by_id:
            continue
        a, b = word(r[t_cols[0]]), word(r[t_cols[1]])
        if " " in a or " " in b or not a or not b:
            multiword += 1
            continue
        rows.append((a, b, by_id[r[0]]))
    target = out / "similarity_multisimlex.tsv"
    write_pairs(target, rows)
    record(log, "similarity_multisimlex", target, " + ".join(MULTISIMLEX),
           pairs=len(rows), multiword_pairs_dropped=multiword)


def labr(out: Path, log: dict, per_class: int, seed: int) -> None:
    text = fetch(LABR, timeout=600).decode("utf-8", errors="replace")
    buckets = {"pos": [], "neg": []}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 5 or not parts[0].strip().isdigit():
            continue
        rating, body = int(parts[0]), NORM(parts[4])
        if len(body.split()) < 10:
            continue                 # too short to pool
        if rating >= 4:
            buckets["pos"].append(body)
        elif rating <= 2:
            buckets["neg"].append(body)
    rng = random.Random(seed)
    root = out / "classification_labr"
    counts = {}
    for label, docs in buckets.items():
        docs = sorted(set(docs))
        rng.shuffle(docs)
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.txt"):
            old.unlink()
        for i, doc in enumerate(docs[:per_class]):
            (folder / f"{i:05d}.txt").write_text(doc + "\n", encoding="utf-8")
        counts[label] = min(len(docs), per_class)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    log["classification_labr"] = {
        "dir": str(root), "url": LABR, "source_sha256": digest, "documents": counts,
        "labels": "pos = rating 4-5, neg = rating 1-2, rating 3 dropped",
        "sample_seed": seed}
    print(f"  ok  classification_labr: {counts}")


def allahim(out: Path, log: dict, raw: Path) -> None:
    """Clone the comparator's repository and harvest analogy / similarity files.

    The layout is not documented, so files are recognised by content: a line of
    four Arabic words is an analogy question, a line of two Arabic words and a
    number is a similarity pair.  What was recognised is printed and recorded --
    inspect it before trusting it.
    """
    repo = raw / "allahim"
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", ALLAHIM, str(repo)],
                       check=True, capture_output=True, timeout=600)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    found = []
    for path in sorted(repo.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        lines = None
        if path.suffix.lower() in (".txt", ".csv", ".tsv"):
            lines = [re.split(r"[\t,; ]+", l.strip())
                     for l in path.read_text(encoding="utf-8-sig", errors="replace").splitlines()]
        elif path.suffix.lower() == ".xlsx":
            try:
                import openpyxl
                book = openpyxl.load_workbook(path, read_only=True, data_only=True)
                lines = [[str(c) for c in row if c is not None]
                         for sheet in book for row in sheet.iter_rows(values_only=True)]
            except ImportError:
                print(f"  --  {path.relative_to(repo)}: needs `pip install openpyxl`")
                continue
        if not lines:
            continue
        analogies, pairs, section_lines, synonym_pairs = [], [], [], []
        for cells in lines:
            cells = [c for c in (x.strip() for x in cells) if c]
            if cells and cells[0].startswith(":"):
                section_lines.append((len(analogies), " ".join(cells)))
                continue
            words = [word(c) for c in cells if ARABIC.match(word(c) or "")]
            nums = [c for c in cells if NUMBER.match(c)]
            if len(words) == 4 and len(cells) == 4:
                analogies.append(words)
            elif len(words) == 2 and len(nums) >= 1 and len(cells) <= 4:
                pairs.append((words[0], words[1], float(nums[-1].replace(",", "."))))
            elif len(words) == 2 and len(cells) == 2 and words[0] != words[1]:
                synonym_pairs.append((words[0], words[1]))
        rel = str(path.relative_to(repo))
        slug = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").lower() or "file"
        if len(analogies) >= 50:
            target = out / f"analogy_allahim_{slug}.txt"
            marks = dict(section_lines)
            with open(target, "w", encoding="utf-8") as sink:
                for i, q in enumerate(analogies):
                    if i in marks:
                        sink.write(marks[i] + "\n")
                    sink.write(" ".join(q) + "\n")
            record(log, target.stem, target, f"{ALLAHIM}@{commit}:{rel}",
                   questions=len(analogies))
            found.append(rel)
        if len(synonym_pairs) >= 30 and not analogies and not pairs:
            unique = list(dict.fromkeys(synonym_pairs))
            target = out / f"synonyms_allahim_{slug}.tsv"
            target.write_text("".join(f"{a}\t{b}\n" for a, b in unique), encoding="utf-8")
            record(log, target.stem, target, f"{ALLAHIM}@{commit}:{rel}",
                   pairs=len(unique), duplicates_dropped=len(synonym_pairs) - len(unique))
            found.append(rel)
        if len(pairs) >= 30:
            target = out / f"similarity_allahim_{slug}.tsv"
            write_pairs(target, pairs)
            record(log, target.stem, target, f"{ALLAHIM}@{commit}:{rel}", pairs=len(pairs))
            found.append(rel)
    listing = [str(p.relative_to(repo)) for p in sorted(repo.rglob("*"))
               if p.is_file() and ".git" not in p.parts]
    log["allahim_repository"] = {"commit": commit, "files": listing, "recognised": found}
    if not found:
        print("  --  allahim: no analogy/similarity file recognised. Files in the "
              "repository:\n        " + "\n        ".join(listing[:40]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["multisimlex", "labr", "allahim"])
    ap.add_argument("--labr-per-class", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sources_file = args.out / "SOURCES.json"
    log = json.loads(sources_file.read_text(encoding="utf-8")) if sources_file.exists() else {}
    jobs = {
        "multisimlex": lambda: multisimlex(args.out, log),
        "labr": lambda: labr(args.out, log, args.labr_per_class, args.seed),
        "allahim": lambda: allahim(args.out, log, args.out / "_raw"),
    }
    failed = {}
    for name in args.only or list(jobs):
        print(f"[{name}]")
        try:
            jobs[name]()
        except Exception as exc:            # one dead URL must not stop the rest
            failed[name] = f"{type(exc).__name__}: {exc}"
            print(f"  FAILED {name}: {failed[name]}")
    log["_fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log["_failed"] = failed
    sources_file.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {sources_file}; failed: {sorted(failed) or 'none'}")


if __name__ == "__main__":
    main()
