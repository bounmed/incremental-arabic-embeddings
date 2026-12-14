#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Held-out classical task: genre of a passage from an OpenITI book.

    python scripts/build_classical_task.py \
        --zip ../data2/OpenITI_data_2025-1-9.zip --out eval/classification_openiti

What it does
------------
1. Reads the header of every Arabic text in the OpenITI release and keeps the
   subject line the source library gave the book (``#META# 021.BookSUBJ``).
2. Maps the subject to one of six coarse genres with the rules in ``GENRES``.
   A subject that matches no genre, two genres, or an excluded pattern
   (lexicography and grammar: the training collection contains dictionaries)
   is dropped.  One text version per book, one book per (author, title).
3. Cuts ONE passage of ``--tokens`` tokens per book, at a seeded position in
   the middle of the book, after removing the OpenITI markup and applying the
   same normaliser as the sentiment sample (``PRESETS['noshakl']``).
   One passage per book: no book can sit on both sides of a fold.
4. Measures, for every candidate passage, the share of its 8-token sequences
   that occur anywhere in the raw training pools (all sources named by the
   corpus specs, normalised the same way).  A passage above ``--max-overlap``
   is dropped: its book, or a long quotation of it, is in the training pool.
5. Draws the same number of passages per genre (seeded) and writes
   ``<out>/<genre>/<nnnnn>.txt`` plus ``<out>/MANIFEST.json`` with the book
   identifier, the subject line, the position and the overlap of each passage.

Nothing here is tuned on a model: labels come from the library metadata and
the sample from the seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabemb.normalize import PRESETS, Normalizer   # noqa: E402

NORM = Normalizer(PRESETS["noshakl"])
TEXT = re.compile(r"-ara\d+(\.(completed|mARkdown|inProgress))?$")
META = re.compile(r"#META#\s*([\w.]+)\s*::\s*(.*)")
HEADER_END = "#META#Header#End#"
# OpenITI mARkdown: page marks, milestones, structural tags, line continuation.
MARKUP = re.compile(r"PageV\d+P\d+[A-Za-z]?|\bms[A-Z]?\d+\b|Milestone\d+|@[A-Za-z_]+@?\d*|"
                    r"#~:[a-z_]+:|~~|%~%|\$[A-Z_]+\$?|###\s*\|+|\|\|+")

# genre -> pattern on the subject line.  Checked on the undiacritized subject.
GENRES = {
    "hadith":  r"حديث",
    "fiqh":    r"فقه|الفتاوى",
    "tafsir":  r"تفسير|التفاسير|علوم القرآن",
    "history": r"تاريخ|تواريخ|التراجم|الطبقات|السيرة|سيرة|البلدان",
    "adab":    r"الأدب|البلاغة|الشعر|دواوين",
    "creed":   r"العقيدة|العقائد",
}
# never used: lexicography and grammar (dictionaries are a training source),
# catch-all shelves, shelves named after one author.
EXCLUDED = r"معاجم|المعاجم|النحو|الصرف|اللغة|لغة|متنوعة|بحوث|كتب ابن|مخطوطات|فهارس"


def genre_of(subject: str) -> str | None:
    if not subject or re.search(EXCLUDED, subject):
        return None
    hits = [g for g, pattern in GENRES.items() if re.search(pattern, subject)]
    return hits[0] if len(hits) == 1 else None


def _h(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def body_tokens(raw: str) -> list[str]:
    cut = raw.find(HEADER_END)
    if cut >= 0:
        raw = raw[cut + len(HEADER_END):]
    return NORM(MARKUP.sub(" ", raw)).split()


# --------------------------------------------------------------------------- #
_GRAMS: frozenset = frozenset()
_FIRST: frozenset = frozenset()
_N = 8


def _scan(path: str) -> set:
    """8-grams of the candidate passages that occur in one training file."""
    found = set()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            tokens = NORM(line).split()
            for j in range(len(tokens) - _N + 1):
                if tokens[j] in _FIRST:
                    key = _h(" ".join(tokens[j:j + _N]))
                    if key in _GRAMS:
                        found.add(key)
    return found


def training_files(configs: Path) -> list[Path]:
    files = set()
    for spec_path in sorted(configs.glob("corpus_*.json")):
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        root = (spec_path.parent / spec.get("root", ".")).resolve()
        for source in spec["sources"]:
            for pattern in source["paths"]:
                files.update(p for p in root.glob(pattern) if p.is_file())
    return sorted(files)


def main() -> None:
    global _GRAMS, _FIRST
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--min-book-tokens", type=int, default=5000)
    ap.add_argument("--max-overlap", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    archive = zipfile.ZipFile(args.zip)
    infos = sorted((i for i in archive.infolist()
                    if not i.is_dir() and TEXT.search(i.filename)), key=lambda i: i.filename)
    print(f"{len(infos)} text versions in the archive", flush=True)

    # ---- 1-2: label, one version per book -------------------------------- #
    books: dict[str, dict] = {}
    funnel = Counter()
    for info in infos:
        name = info.filename.rsplit("/", 1)[-1]
        book = ".".join(name.split(".")[:2])
        funnel["versions"] += 1
        if book in books:
            funnel["other_version_of_a_kept_book"] += 1
            continue
        with archive.open(info) as handle:
            head = handle.read(8000).decode("utf-8", errors="replace")
        meta = {k: v.strip() for k, v in META.findall(head)}
        subject = NORM(meta.get("021.BookSUBJ", ""))
        genre = genre_of(subject)
        if genre is None:
            funnel["no_single_genre"] += 1
            continue
        books[book] = {"book": book, "version": name, "path": info.filename,
                       "subject": subject, "genre": genre}
    print("labelled books:", dict(Counter(b["genre"] for b in books.values())), flush=True)

    # ---- 3: one passage per book ----------------------------------------- #
    rng = random.Random(args.seed)
    candidates = []
    for book in sorted(books):
        entry = books[book]
        tokens = body_tokens(archive.read(entry["path"]).decode("utf-8", errors="replace"))
        if len(tokens) < args.min_book_tokens:
            funnel["book_too_short"] += 1
            continue
        low, high = len(tokens) // 10, len(tokens) - len(tokens) // 10 - args.tokens
        start = rng.randint(low, high)
        entry.update(book_tokens=len(tokens), start=start,
                     tokens=tokens[start:start + args.tokens])
        candidates.append(entry)
    print("candidate passages:", dict(Counter(c["genre"] for c in candidates)), flush=True)

    # ---- 4: overlap with the raw training pools --------------------------- #
    for c in candidates:
        c["grams"] = {_h(" ".join(c["tokens"][j:j + _N]))
                      for j in range(len(c["tokens"]) - _N + 1)}
    _GRAMS = frozenset().union(*(c["grams"] for c in candidates))
    _FIRST = frozenset(c["tokens"][j] for c in candidates
                       for j in range(len(c["tokens"]) - _N + 1))
    files = training_files(args.configs)
    size = sum(f.stat().st_size for f in files)
    print(f"scanning {len(files)} training files ({size / 1e9:.1f} GB)", flush=True)
    found: set = set()
    with Pool(args.jobs) as pool:           # fork: workers see _GRAMS and _FIRST
        for part in pool.imap_unordered(_scan, [str(f) for f in files], chunksize=8):
            found |= part
    for c in candidates:
        c["overlap"] = round(len(c["grams"] & found) / len(c["grams"]), 4)
        del c["grams"]
    kept = [c for c in candidates if c["overlap"] <= args.max_overlap]
    funnel["passage_in_training_pool"] = len(candidates) - len(kept)

    # ---- 5: balanced draw -------------------------------------------------- #
    by_genre = defaultdict(list)
    for c in kept:
        by_genre[c["genre"]].append(c)
    available = {g: len(v) for g, v in sorted(by_genre.items())}
    n = min(args.per_class, min(available.values()))
    print(f"after the overlap filter: {available}; drawing {n} per genre", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for genre in sorted(by_genre):
        pool_ = sorted(by_genre[genre], key=lambda c: c["book"])
        rng.shuffle(pool_)
        folder = args.out / genre
        folder.mkdir(exist_ok=True)
        for old in folder.glob("*.txt"):
            old.unlink()
        for i, c in enumerate(sorted(pool_[:n], key=lambda c: c["book"])):
            (folder / f"{i:05d}.txt").write_text(" ".join(c["tokens"]) + "\n", encoding="utf-8")
            manifest_rows.append({"file": f"{genre}/{i:05d}.txt", "genre": genre,
                                  "book": c["book"], "version": c["version"],
                                  "subject": c["subject"], "book_tokens": c["book_tokens"],
                                  "start_token": c["start"], "overlap_8gram_share": c["overlap"]})

    def spread(values):
        values = sorted(values)
        pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
        return {"n": len(values), "median": pick(0.5), "p90": pick(0.9), "p99": pick(0.99),
                "max": values[-1], "zero": sum(v == 0 for v in values)}

    manifest = {
        "task": "genre of a 200-token passage, one passage per book",
        "archive": args.zip.name,
        "archive_bytes": args.zip.stat().st_size,
        "label_source": "#META# 021.BookSUBJ of the text header (subject given by the source library)",
        "genre_rules": GENRES, "excluded_subjects": EXCLUDED,
        "seed": args.seed, "tokens_per_passage": args.tokens,
        "min_book_tokens": args.min_book_tokens, "per_class": n,
        "normaliser": PRESETS["noshakl"].as_dict(),
        "funnel": dict(funnel), "books_available_after_filter": available,
        "overlap": {"ngram": _N, "threshold": args.max_overlap,
                    "training_files": len(files), "training_bytes": size,
                    "candidates": spread([c["overlap"] for c in candidates]),
                    "kept_sample": spread([r["overlap_8gram_share"] for r in manifest_rows])},
        "documents": manifest_rows,
    }
    (args.out / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(manifest_rows)} passages to {args.out}", flush=True)
    print("overlap of candidates:", manifest["overlap"]["candidates"])
    print("overlap of the sample:", manifest["overlap"]["kept_sample"])


if __name__ == "__main__":
    main()
