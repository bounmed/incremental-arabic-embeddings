# -*- coding: utf-8 -*-
"""Token budgets: what makes two corpus compositions comparable."""
import json
import tempfile
import unittest
from pathlib import Path

from arabemb.build_corpus import build
from arabemb.corpus import CorpusSource, StreamingCorpus
from arabemb.normalize import PRESETS, Normalizer

SENT = "العلم نور والجهل ظلام والمعرفة خير من المال\n"


class TestTokenBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        # "big" has 40 files, "small" has 4 -- a 10x natural imbalance.
        # Uniqueness markers must be Arabic LETTERS: the normalizer strips
        # digits, so digit-based markers collapse every file to one sentence
        # and deduplication then removes all but the first.
        letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
        def tag(n: int) -> str:
            return "".join(letters[int(c)] for c in str(n)) or letters[0]
        # The per-source marker matters too: without it the two sources emit
        # identical sentences and the second is deduplicated away to zero.
        for marker, name, count in (("سين", "big", 40), ("قاف", "small", 4)):
            d = self.root / name
            d.mkdir()
            for i in range(count):
                (d / f"{i}.txt").write_text(
                    "".join(f"العلم نور والجهل ظلام {marker}{tag(i)}ك{tag(j)}\n"
                            for j in range(30)),
                    encoding="utf-8")
        self.norm = Normalizer(PRESETS["noshakl"])

    def _sources(self):
        return [
            CorpusSource("big", sorted((self.root / "big").glob("*.txt")), "books"),
            CorpusSource("small", sorted((self.root / "small").glob("*.txt")), "news"),
        ]

    def test_unbudgeted_corpus_is_dominated_by_the_large_source(self):
        c = StreamingCorpus(self._sources(), self.norm)
        list(c)
        big, small = c.stats["big"]["tokens"], c.stats["small"]["tokens"]
        self.assertGreater(big / small, 5, "setup should be imbalanced")

    def test_budget_caps_the_total(self):
        c = StreamingCorpus(self._sources(), self.norm, token_budget=600)
        total = sum(len(s) for s in c)
        self.assertLessEqual(total, 600 + 20)   # overshoot bounded by a sentence

    def test_equal_mode_gives_each_source_the_same_share(self):
        c = StreamingCorpus(self._sources(), self.norm,
                            token_budget=400, budget_mode="equal")
        self.assertEqual(set(c.allocations().values()), {200})
        list(c)
        self.assertAlmostEqual(c.stats["big"]["tokens"],
                               c.stats["small"]["tokens"], delta=20)

    def test_proportional_mode_tracks_source_size(self):
        c = StreamingCorpus(self._sources(), self.norm,
                            token_budget=1100, budget_mode="proportional")
        alloc = c.allocations()
        self.assertGreater(alloc["big"], alloc["small"] * 5)

    def test_truncated_source_is_a_seeded_sample_not_the_first_files(self):
        a = StreamingCorpus(self._sources(), self.norm, token_budget=300,
                            budget_seed=1)
        b = StreamingCorpus(self._sources(), self.norm, token_budget=300,
                            budget_seed=2)
        first_a = " ".join(next(iter(a)))
        first_b = " ".join(next(iter(b)))
        self.assertNotEqual(first_a, first_b, "different seeds -> different sample")
        # and the same seed is reproducible
        c = StreamingCorpus(self._sources(), self.norm, token_budget=300,
                            budget_seed=1)
        self.assertEqual(first_a, " ".join(next(iter(c))))

    def test_stats_record_files_used_and_truncation(self):
        c = StreamingCorpus(self._sources(), self.norm, token_budget=300)
        list(c)
        stats = c.stats["big"]
        self.assertEqual(stats["files_available"], 40)
        self.assertLess(stats["files_used"], 40)
        self.assertIn("truncated_mid_file", stats)

    def test_manifest_records_the_budget(self):
        spec = self.root / "s.json"
        spec.write_text(json.dumps({"root": ".", "sources": [
            {"name": "big", "genre": "books", "paths": ["big/*.txt"]},
            {"name": "small", "genre": "news", "paths": ["small/*.txt"]}]}),
            encoding="utf-8")
        manifest = build(spec, self.root / "out.txt", token_budget=500)
        self.assertEqual(manifest["token_budget"], 500)
        self.assertEqual(manifest["budget_mode"], "proportional")
        self.assertLessEqual(manifest["tokens"], 520)


if __name__ == "__main__":
    unittest.main()


class TestWeightMode(unittest.TestCase):
    """Explicit per-source weights: how a genre-balanced corpus is expressed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
        for marker, name, count in (("سين", "big", 60), ("قاف", "small", 3)):
            d = self.root / name
            d.mkdir()
            for i in range(count):
                (d / f"{i}.txt").write_text(
                    "".join(f"العلم نور والجهل ظلام {marker}{letters[i % 26]}ك"
                            f"{letters[j % 26]}\n" for j in range(40)),
                    encoding="utf-8")
        self.norm = Normalizer(PRESETS["noshakl"])

    def _sources(self, w_big, w_small):
        return [
            CorpusSource("big", sorted((self.root / "big").glob("*.txt")),
                         "books", weight=w_big),
            CorpusSource("small", sorted((self.root / "small").glob("*.txt")),
                         "news", weight=w_small),
        ]

    def test_equal_weights_beat_natural_imbalance(self):
        c = StreamingCorpus(self._sources(0.5, 0.5), self.norm,
                            token_budget=600, budget_mode="weight")
        self.assertEqual(c.allocations(), {"big": 300, "small": 300})
        list(c)
        self.assertAlmostEqual(c.stats["big"]["tokens"],
                               c.stats["small"]["tokens"], delta=20)

    def test_weights_need_not_sum_to_one(self):
        c = StreamingCorpus(self._sources(3, 1), self.norm,
                            token_budget=400, budget_mode="weight")
        self.assertEqual(c.allocations(), {"big": 300, "small": 100})

    def test_weight_mode_overrides_byte_proportionality(self):
        proportional = StreamingCorpus(self._sources(0.5, 0.5), self.norm,
                                       token_budget=600).allocations()
        weighted = StreamingCorpus(self._sources(0.5, 0.5), self.norm,
                                   token_budget=600,
                                   budget_mode="weight").allocations()
        self.assertGreater(proportional["big"], proportional["small"] * 5)
        self.assertEqual(weighted["big"], weighted["small"])

    def test_weight_is_read_from_the_spec(self):
        spec = self.root / "s.json"
        spec.write_text(json.dumps({"root": ".", "sources": [
            {"name": "big", "genre": "books", "weight": 0.25, "paths": ["big/*.txt"]},
            {"name": "small", "genre": "news", "weight": 0.75, "paths": ["small/*.txt"]}]}),
            encoding="utf-8")
        manifest = build(spec, self.root / "out.txt", token_budget=800,
                         budget_mode="weight")
        self.assertEqual(manifest["budget_mode"], "weight")
        by_name = {s["name"]: s["stats"]["token_budget"] for s in manifest["sources"]}
        self.assertEqual(by_name, {"big": 200, "small": 600})
