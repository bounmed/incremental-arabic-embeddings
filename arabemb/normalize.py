# -*- coding: utf-8 -*-
"""Orthographic normalisation for Arabic text.

Design rule: every transformation is a *separate, independently switchable*
step.  This matters for the diacritisation study - the original pipeline
removed the tatweel (U+0640) inside the same regex as the diacritics, so the
"diacritised" and "undiacritised" corpora differed by more than diacritics and
the comparison was confounded.  Here, tatweel removal is its own flag and is
applied to *both* arms of the ablation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict

# --------------------------------------------------------------------------- #
# Character inventories
# --------------------------------------------------------------------------- #

# Arabic diacritics (harakat / tanwin / shadda / sukun / Quranic marks).
# Complete set, unlike the partial class used previously.
DIACRITICS = (
    "ؐ-ؚ"   # Quranic annotation signs
    "ً-ٟ"   # tanwin, harakat, shadda, sukun, extended marks
    "ٰ"          # superscript alef
    "ۖ-ۜ"   # small high Quranic marks
    "۟-ۨ"
    "۪-ۭ"
    "࣓-࣡"
    "ࣣ-ࣿ"
)
RE_DIACRITICS = re.compile(f"[{DIACRITICS}]")

TATWEEL = "ـ"
RE_TATWEEL = re.compile(f"{TATWEEL}+")

# Punctuation: Arabic-specific + Latin + typographic. Kept explicit so the
# inventory is auditable and reportable in the paper.
PUNCTUATION = (
    "،؛؟٪-٭۔"          # ، ؛ ؟ ٪ ٫ ٬ ٭ ۔
    "«»‘’“”…"      # « » ‘ ’ “ ” …
    "!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~"
    "–—•·"
)
RE_PUNCT = re.compile(f"[{PUNCTUATION}]")

RE_TAGS = re.compile(r"<[^>]{0,200}>")
RE_BOM = re.compile("[﻿​-‏‪-‮⁦-⁩]")
RE_DIGITS = re.compile(r"[0-9٠-٩۰-۹]+")
RE_LATIN = re.compile(r"[A-Za-z]+")
RE_ARABIC_CHAR = re.compile(r"[ء-غف-ي]")
RE_WS = re.compile(r"\s+")
RE_REPEAT = re.compile(r"(.)\1{2,}")


@dataclass(frozen=True)
class NormalizerConfig:
    """One flag per transformation. Serialised into the corpus manifest."""

    nfkc: bool = True                  # Unicode compatibility normalisation
    strip_tags: bool = True            # remove <...> markup left by scraping
    strip_controls: bool = True        # BOM, zero-width, bidi controls
    remove_tatweel: bool = True        # kashida - applied to BOTH ablation arms
    remove_diacritics: bool = False    # <- the variable under study
    remove_punctuation: bool = True
    remove_digits: bool = True
    remove_latin: bool = True
    collapse_repeats: bool = True      # ههههه -> هه
    normalize_alef: bool = False       # أ إ آ ٱ -> ا   (documented ablation)
    normalize_yeh: bool = False        # ى -> ي, ؤ ئ -> و ي
    normalize_teh_marbuta: bool = False  # ة -> ه
    min_arabic_ratio: float = 0.5      # drop lines that are mostly non-Arabic

    def as_dict(self) -> dict:
        return asdict(self)


class Normalizer:
    """Applies a :class:`NormalizerConfig` to raw text."""

    def __init__(self, config: NormalizerConfig | None = None) -> None:
        self.cfg = config or NormalizerConfig()

    # -- single line ------------------------------------------------------- #
    def __call__(self, text: str) -> str:
        cfg = self.cfg
        if cfg.strip_tags:
            text = RE_TAGS.sub(" ", text)
        if cfg.strip_controls:
            text = RE_BOM.sub("", text)
        if cfg.nfkc:
            # NFKC folds Arabic presentation forms (U+FB50..U+FEFF) back to
            # their canonical letters, so ligatures such as U+FC62 no longer
            # need ad-hoc handling.
            text = unicodedata.normalize("NFKC", text)
        if cfg.remove_tatweel:
            text = RE_TATWEEL.sub("", text)
        if cfg.remove_diacritics:
            text = RE_DIACRITICS.sub("", text)
        if cfg.remove_punctuation:
            text = RE_PUNCT.sub(" ", text)
        if cfg.remove_digits:
            text = RE_DIGITS.sub(" ", text)
        if cfg.remove_latin:
            text = RE_LATIN.sub(" ", text)
        if cfg.collapse_repeats:
            text = RE_REPEAT.sub(r"\1\1", text)
        if cfg.normalize_alef:
            text = re.sub("[آأإٱ]", "ا", text)
        if cfg.normalize_yeh:
            text = text.replace("ى", "ي")
        if cfg.normalize_teh_marbuta:
            text = text.replace("ة", "ه")
        return RE_WS.sub(" ", text).strip()

    # -- filtering --------------------------------------------------------- #
    def arabic_ratio(self, text: str) -> float:
        stripped = text.replace(" ", "")
        if not stripped:
            return 0.0
        return len(RE_ARABIC_CHAR.findall(stripped)) / len(stripped)

    def keep(self, text: str) -> bool:
        return bool(text) and self.arabic_ratio(text) >= self.cfg.min_arabic_ratio

    def tokenize(self, text: str) -> list[str]:
        return self(text).split()


# --------------------------------------------------------------------------- #
# Named presets used by the experiments in the paper
# --------------------------------------------------------------------------- #
PRESETS: dict[str, NormalizerConfig] = {
    # Arm A of the diacritisation study: diacritics preserved.
    "shakl": NormalizerConfig(remove_diacritics=False),
    # Arm B: identical in every respect except diacritics are stripped.
    "noshakl": NormalizerConfig(remove_diacritics=True),
    # Aggressive orthographic folding, reported as a separate ablation.
    "noshakl_folded": NormalizerConfig(
        remove_diacritics=True,
        normalize_alef=True,
        normalize_yeh=True,
        normalize_teh_marbuta=True,
    ),
}
