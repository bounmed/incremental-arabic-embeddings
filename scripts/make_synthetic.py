#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Write a small synthetic Arabic-script collection with the layout of the real one.

The study's raw text cannot be redistributed.  This fixture has the same
folder layout, the same file names the corpus specifications expect, and the
properties the pipeline has to cope with -- clitics glued to words, partly and
fully diacritized sentences, the same sentence under two vocalisations,
stand-alone diacritics, three genres with different vocabularies -- so the
whole pipeline can be run end to end by anyone in a few minutes.  The text is
random: the numbers it produces mean nothing.

    python scripts/make_synthetic.py --data ../data --eval eval
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
MARKS = "َُِْ"            # fatha damma kasra sukun
SHADDA, TANWIN = "ّ", "ً"
CLITICS = ("", "", "", "", "ال", "و", "ب", "ل", "وال", "بال")


def stems(rng: random.Random, n: int) -> list[str]:
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(LETTERS) for _ in range(rng.randint(4, 6))))
    return sorted(out)


def vocalise(word: str, rng: random.Random, heavy: bool) -> str:
    out = []
    for ch in word:
        out.append(ch)
        if heavy:
            out.append(SHADDA + rng.choice(MARKS[:3]) if rng.random() < 0.5 else rng.choice(MARKS))
        elif rng.random() < 0.6:
            out.append(rng.choice(MARKS))
    return "".join(out)


class Genre:
    def __init__(self, rng, shared, own, diacritized, heavy):
        self.rng, self.diacritized, self.heavy = rng, diacritized, heavy
        self.words = shared + own
        # Zipf-like weights; the genre's own words are mid-frequency
        self.weights = [1 / (r + 3) for r in range(len(shared))] + \
                       [1 / (r + 40) for r in range(len(own))]

    def sentence(self) -> str:
        rng = self.rng
        tokens = [rng.choice(CLITICS) + w for w in
                  rng.choices(self.words, self.weights, k=rng.randint(7, 18))]
        roll = rng.random()
        if roll < self.heavy:
            tokens = [vocalise(t, rng, heavy=True) for t in tokens]
        elif roll < self.heavy + self.diacritized:
            tokens = [vocalise(t, rng, heavy=False) if rng.random() < 0.7 else t for t in tokens]
            if rng.random() < 0.05:
                tokens.insert(rng.randrange(len(tokens)), TANWIN)   # stand-alone diacritic
        return " ".join(tokens) + "."

    def document(self, sentences: int) -> str:
        lines, previous = [], None
        for _ in range(sentences):
            s = self.sentence()
            lines.append(s)
            if previous and self.rng.random() < 0.03:
                # the same sentence again, vocalised differently
                lines.append(" ".join(vocalise(t, self.rng, False) for t in previous.rstrip(".").split()) + ".")
            previous = s
        return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True,
                    help="the folder the corpus specifications call data/ "
                         "(its parent is their `root`)")
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--sentences", type=int, default=30000,
                    help="sentences per genre (about 12 tokens each)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    pool = stems(rng, 3200)
    rng.shuffle(pool)
    shared, news_own, lex_own, book_own = pool[:800], pool[800:1600], pool[1600:2400], pool[2400:]
    news = Genre(rng, shared, news_own, diacritized=0.03, heavy=0.0)
    lexicon = Genre(rng, shared, lex_own, diacritized=0.45, heavy=0.04)
    books = Genre(rng, shared, book_own, diacritized=0.30, heavy=0.03)

    root, n = args.data, args.sentences
    (root / "corpora").mkdir(parents=True, exist_ok=True)
    for name, share in (("osac-uft8.txt", 0.7), ("bbc-arabic-utf8.txt", 0.15),
                        ("cnn-arabic-utf8.txt", 0.15)):
        (root / "corpora" / name).write_text(news.document(int(n * 0.9 * share)), encoding="utf-8")
    (root / "corpora" / "quran-simple-clean.txt").write_text(books.document(60), encoding="utf-8")
    side = root.parent / "dictionaries data"
    side.mkdir(parents=True, exist_ok=True)
    (side / "aldictionaries.txt").write_text(lexicon.document(n // 2), encoding="utf-8")
    for folder, genre, files, total in (("maajims_txt", lexicon, 12, n),
                                        ("maktabatalfeker", books, 40, n * 3)):
        (root / folder).mkdir(parents=True, exist_ok=True)
        for i in range(files):
            (root / folder / f"{i:03d}.txt").write_text(
                genre.document(total // files), encoding="utf-8")

    # evaluation sets with the file names the scripts look for
    ev = args.eval
    for label, own in (("pos", news_own[:300]), ("neg", news_own[300:600])):
        folder = ev / "classification_labr" / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(150):
            words = rng.choices(shared[:400], k=14) + rng.choices(own, k=6)
            rng.shuffle(words)
            (folder / f"{i:05d}.txt").write_text(" ".join(words) + "\n", encoding="utf-8")
    frequent = shared[:300]
    (ev / "synonyms_synthetic.tsv").write_text(
        "".join(f"{w}\tال{w}\n" for w in frequent[40:100]), encoding="utf-8")
    quads = [rng.sample(frequent, 4) for _ in range(120)]
    (ev / "analogy_synthetic.txt").write_text(
        ": synthetic\n" + "".join(" ".join(q) + "\n" for q in quads), encoding="utf-8")
    print(f"wrote the synthetic collection under {root.parent} and evaluation sets in {ev}")


if __name__ == "__main__":
    main()
