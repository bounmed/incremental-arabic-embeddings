# -*- coding: utf-8 -*-
"""Paired diacritization arms: one set of decisions, two aligned files."""
import json
import tempfile
import unittest
from pathlib import Path

from arabemb.build_corpus import build
from arabemb.normalize import PRESETS, Normalizer
from arabemb.paired import build_paired

LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def tag(n: int) -> str:
    return "".join(LETTERS[int(c)] for c in str(n))


class TestPaired(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        for name, count in (("lex", 6), ("news", 3)):
            folder = self.root / name
            folder.mkdir()
            for i in range(count):
                lines = []
                for j in range(40):
                    lines.append(f"العلم نور والجهل ظلام {name[0] * 0}سين{tag(i)}ك{tag(j)}")
                    if j % 5 == 0:      # fully vocalised: ratio < 0.5 with diacritics
                        lines.append("شَدًّا مَدًّا حَقًّا جِدًّا " + "".join(
                            c + "\u0651\u064e" for c in f"ض{tag(i)}ك{tag(j)}"))
                    if j % 7 == 0:      # same bare text, two vocalisations
                        lines.append(f"كتب الولد درسه ص{tag(i)}ك{tag(j)}")
                        lines.append(f"كَتَبَ الولد درسه ص{tag(i)}ك{tag(j)}")
                    if j % 11 == 0:     # a stand-alone diacritic token
                        lines.append(f"هذا سطر فيه ً علامة منفردة ط{tag(i)}ك{tag(j)}")
                (folder / f"{i}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.spec = self.root / "spec.json"
        self.spec.write_text(json.dumps({"root": ".", "sources": [
            {"name": "lex", "genre": "lexicon", "paths": ["lex/*.txt"]},
            {"name": "news", "genre": "news", "paths": ["news/*.txt"]}]}), encoding="utf-8")

    def _both(self, **kw):
        prefix = self.root / "out" / "c"
        manifests = build_paired(self.spec, prefix, **kw)
        a = Path(f"{prefix}.noshakl.txt").read_text(encoding="utf-8").splitlines()
        b = Path(f"{prefix}.shakl.txt").read_text(encoding="utf-8").splitlines()
        return manifests, a, b

    def test_primary_arm_equals_the_independent_build(self):
        for kw in ({}, {"token_budget": 900}, {"token_budget": 700, "budget_seed": 7},
                   {"token_budget": 800, "budget_mode": "equal"}, {"limit_sentences": 50}):
            with self.subTest(kw=kw):
                self._both(**kw)
                solo = self.root / "solo.txt"
                build(self.spec, solo, preset="noshakl", **kw)
                self.assertEqual(
                    solo.read_bytes(),
                    (self.root / "out" / "c.noshakl.txt").read_bytes())

    def test_lines_are_aligned_and_differ_only_in_diacritics(self):
        _, a, b = self._both(token_budget=900)
        self.assertEqual(len(a), len(b))
        strip = Normalizer(PRESETS["noshakl"])
        self.assertEqual([strip(line) for line in b], a)
        self.assertTrue(any(x != y for x, y in zip(a, b)), "no diacritics survived")

    def test_independent_arms_are_not_paired_and_the_audit_says_why(self):
        manifests, a, b = self._both()
        solo = self.root / "solo_shakl.txt"
        build(self.spec, solo, preset="shakl")
        independent = solo.read_text(encoding="utf-8").splitlines()
        self.assertNotEqual(independent, b)
        audit = manifests["noshakl"]["pairing"]
        self.assertGreater(audit["sentences_secondary_filter_would_drop"], 0)
        self.assertGreater(audit["duplicates_differing_only_in_secondary"], 0)
        self.assertGreater(audit["secondary_minus_primary_tokens"], 0)
        # the independent build = paired arm - filtered + extra vocalisations
        self.assertEqual(
            len(independent),
            len(b) - audit["sentences_secondary_filter_would_drop"]
            + audit["duplicates_differing_only_in_secondary"])

    def test_manifests_describe_each_arm(self):
        manifests, a, b = self._both(token_budget=900)
        self.assertEqual(manifests["noshakl"]["sentences"], len(a))
        self.assertEqual(manifests["shakl"]["tokens"], sum(len(l.split()) for l in b))
        self.assertEqual(manifests["noshakl"]["tokens"], sum(len(l.split()) for l in a))
        self.assertEqual(manifests["shakl"]["preset"], "shakl")


if __name__ == "__main__":
    unittest.main()
