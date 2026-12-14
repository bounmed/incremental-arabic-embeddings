# -*- coding: utf-8 -*-
"""Cumulative-frequency thresholding: no word is lost to per-increment counting."""
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from arabemb import pending
from arabemb.incremental import resolve_history, update
from arabemb.train import TrainConfig, train

LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def make_words(n, rng):
    words = set()
    while len(words) < n:
        words.add("".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 6))))
    return sorted(words)


def write_corpus(path, rng, common, extra=(), sentences=1500):
    """``extra`` is ``[(word, occurrences)]`` planted one per sentence."""
    lines = [[rng.choice(common) for _ in range(8)] for _ in range(sentences)]
    slots = iter(rng.sample(range(sentences), sum(n for _, n in extra)))
    for word, n in extra:
        for _ in range(n):
            lines[next(slots)][3] = word
    path.write_text("\n".join(" ".join(l) for l in lines) + "\n", encoding="utf-8")


class TestSplitIncrement(unittest.TestCase):
    def test_three_way_decision(self):
        vocab = {"known": 0}
        carried = Counter({"slow": 6, "never": 2})
        inc = Counter({"known": 3, "slow": 6, "never": 1, "fresh": 12, "once": 1})
        freq, grad, after = pending.split_increment(inc, vocab, carried, 10)
        self.assertEqual(freq, {"known": 3, "slow": 12, "fresh": 12})
        self.assertEqual(grad, {"slow", "fresh"})
        self.assertEqual(after, Counter({"never": 3, "once": 1}))
        self.assertEqual(carried, Counter({"slow": 6, "never": 2}))  # not mutated


class TestCumulativeUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = random.Random(7)
        words = make_words(203, rng)
        common, cls.slow, cls.late, cls.rare = words[:200], words[200], words[201], words[202]
        cls.base, cls.inc1, cls.inc2 = (root / n for n in ("base.txt", "i1.txt", "i2.txt"))
        # slow: 6 + 6 (crosses at inc1 only cumulatively); late: 4 + 3 + 4
        # (crosses at inc2); rare: 2 + 1 + 1 (never)
        write_corpus(cls.base, rng, common, [(cls.slow, 6), (cls.late, 4), (cls.rare, 2)])
        write_corpus(cls.inc1, rng, common, [(cls.slow, 6), (cls.late, 3), (cls.rare, 1)])
        write_corpus(cls.inc2, rng, common, [(cls.late, 4), (cls.rare, 1)])
        cls.model = root / "m.model"
        train(cls.base, cls.model, TrainConfig(vector_size=20, epochs=1, min_count=10))
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _kv(self, path):
        from gensim.models import KeyedVectors
        return KeyedVectors.load(str(path) + ".kv")

    def test_per_increment_threshold_loses_the_word(self):
        out = self.root / "inc.v2.model"
        update(self.model, self.inc1, out_path=out, epochs=1, measure_drift=False)
        self.assertNotIn(self.slow, self._kv(out).key_to_index)
        self.assertFalse(pending.pending_path(out).exists())

    def test_cumulative_threshold_admits_it_and_matches_retraining(self):
        v2 = self.root / "cum.v2.model"
        m2 = update(self.model, self.inc1, out_path=v2, epochs=1,
                    measure_drift=False, threshold="cumulative", replay=True)
        kv2 = self._kv(v2)
        self.assertIn(self.slow, kv2.key_to_index)
        self.assertNotIn(self.late, kv2.key_to_index)
        self.assertEqual(kv2.get_vecattr(self.slow, "count"), 12)
        self.assertEqual(m2["update"]["admitted_only_by_cumulative_count"], 1)
        self.assertEqual(m2["update"]["replay_sentences"], 6)
        self.assertEqual(m2["update"]["pending_source"], "bootstrapped from history")
        self.assertEqual(m2["history"], [str(self.base), str(self.inc1)])
        state = pending.load(v2)
        self.assertEqual(state["counts"][self.late], 7)
        self.assertEqual(state["counts"][self.rare], 3)

        # second step: sidecar + manifest history, nothing passed explicitly
        v3 = self.root / "cum.v3.model"
        m3 = update(v2, self.inc2, out_path=v3, epochs=1, measure_drift=False,
                    threshold="cumulative", replay=True)
        kv3 = self._kv(v3)
        self.assertIn(self.late, kv3.key_to_index)
        self.assertNotIn(self.rare, kv3.key_to_index)
        self.assertEqual(m3["update"]["pending_source"], "sidecar")
        self.assertEqual(m3["update"]["replay_sentences"], 7)
        self.assertEqual(m3["version"], 3)

        # the vocabulary now equals that of a model retrained on the union
        union = self.root / "union.txt"
        union.write_text("".join(p.read_text(encoding="utf-8")
                                 for p in (self.base, self.inc1, self.inc2)),
                         encoding="utf-8")
        ref = self.root / "ref.model"
        train(union, ref, TrainConfig(vector_size=20, epochs=1, min_count=10))
        self.assertEqual(set(kv3.key_to_index), set(self._kv(ref).key_to_index))

    def test_missing_history_is_an_error_not_a_silent_fallback(self):
        with self.assertRaises(FileNotFoundError):
            update(self.model, self.inc1, out_path=self.root / "x.model", epochs=1,
                   measure_drift=False, threshold="cumulative",
                   history=[self.root / "gone.txt"])

    def test_replay_requires_cumulative(self):
        with self.assertRaises(ValueError):
            update(self.model, self.inc1, epochs=1, replay=True)


class TestResolveHistory(unittest.TestCase):
    def test_explicit_wins(self):
        self.assertEqual(resolve_history({"history": ["a"]}, [Path("b")]), [Path("b")])

    def test_base_model(self):
        self.assertEqual(resolve_history({"version": 1, "corpus": {"path": "b.txt"}}, None),
                         [Path("b.txt")])

    def test_legacy_deep_chain_cannot_be_guessed(self):
        legacy = {"version": 3, "corpus": {"path": "b.txt"}, "update": {"corpus": "i2.txt"}}
        self.assertEqual(resolve_history(legacy, None), [])


if __name__ == "__main__":
    unittest.main()
