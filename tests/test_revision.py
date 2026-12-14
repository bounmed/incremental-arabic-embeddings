# -*- coding: utf-8 -*-
"""The measurements added for the revision, on a synthetic stream."""
import json
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from arabemb import pending
from arabemb.extrinsic import classify, paired_bootstrap
from arabemb.fidelity import initial_vectors, simulate_rules
from arabemb.incremental import update
from arabemb.train import TrainConfig, train
from tests.test_cumulative import make_words, write_corpus

ROOT = Path(__file__).resolve().parents[1]


class TestRevision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        rng = random.Random(11)
        words = make_words(206, rng)
        common = words[:200]
        cls.slow, cls.late, cls.rare, cls.fresh, cls.early, cls.twice = words[200:]
        cls.base, cls.inc1, cls.inc2, cls.inc3 = (
            root / n for n in ("base.txt", "i1.txt", "i2.txt", "i3.txt"))
        # slow 6+6: cumulative admits at update 1; late 4+3+4: at update 2;
        # fresh 0+12: both rules at update 1; rare never;
        # early 5+6+11: cumulative at update 1, the increment rule catches up at update 2
        write_corpus(cls.base, rng, common, [(cls.slow, 6), (cls.late, 4), (cls.rare, 2),
                                             (cls.early, 5)])
        write_corpus(cls.inc1, rng, common, [(cls.slow, 6), (cls.late, 3), (cls.rare, 1),
                                             (cls.fresh, 12), (cls.early, 6)])
        write_corpus(cls.inc2, rng, common, [(cls.late, 4), (cls.rare, 1), (cls.early, 11)])
        write_corpus(cls.inc3, rng, common, [(cls.twice, 12)])
        cls.union = root / "union.txt"
        cls.union.write_text("".join(p.read_text(encoding="utf-8") for p in (
            cls.base, cls.inc1, cls.inc2, cls.inc3)), encoding="utf-8")
        cls.model, cls.ref = root / "m.model", root / "ref.model"
        train(cls.base, cls.model, TrainConfig(vector_size=20, epochs=1, min_count=10, seed=5))
        train(cls.union, cls.ref, TrainConfig(vector_size=20, epochs=1, min_count=10, seed=6))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _kv(self, path):
        from gensim.models import KeyedVectors
        return KeyedVectors.load(str(path) + ".kv")

    def _sim(self):
        base = self._kv(self.model)
        counts = [pending.count_tokens(p)[0] for p in (self.inc1, self.inc2, self.inc3)]
        return simulate_rules(base.key_to_index,
                              pending.bootstrap(base.key_to_index, [self.base]), counts, 10)

    def test_counting_predicts_what_each_rule_admits(self):
        sim = self._sim()
        v = sim["versions"]
        self.assertEqual([x["cumulative"]["admitted_only_by_cumulative_count"] for x in v],
                         [2, 1, 0])                       # slow+early, late, -
        self.assertEqual([x["per_increment"]["admitted"] for x in v], [1, 1, 1])
        self.assertEqual([x["gap_cumulative_minus_per_increment"] for x in v], [2, 2, 2])
        self.assertEqual(
            [x["per_increment_catches_up_on_earlier_cumulative_only"] for x in v], [0, 1, 0])
        # sum of "only cumulative" minus the catch-ups is the final gap
        self.assertEqual(3 - 1, v[-1]["gap_cumulative_minus_per_increment"])
        self.assertEqual(sim["cumulative_vocabulary"], set(self._kv(self.ref).key_to_index))
        self.assertNotIn(self.rare, sim["cumulative_vocabulary"])

    def test_initial_vectors_are_the_ones_gensim_assigned(self):
        from gensim.models import Word2Vec
        model = Word2Vec.load(str(self.model))
        before = len(model.wv)
        for path in (self.inc1, self.inc3):               # two successive expansions
            model.build_vocab(corpus_file=str(path), update=True)
        added = model.wv.index_to_key[before:]
        self.assertGreaterEqual(len(added), 2)
        start = initial_vectors(model.wv, added, seed=5)
        for word in added:
            np.testing.assert_array_equal(start[word], model.wv[word])

    def test_random_replay_matches_the_token_target(self):
        out = self.root / "random.txt"
        s1 = pending.select_random([self.base, self.inc1], 4000, out, seed=3)
        first = out.read_text(encoding="utf-8")
        s2 = pending.select_random([self.base, self.inc1], 4000, out, seed=3)
        self.assertEqual((s1, first), (s2, out.read_text(encoding="utf-8")))
        self.assertLess(abs(s1[1] - 4000), 400)
        self.assertEqual(pending.select_random([self.base], 0, out), (0, 0))

    def test_chain_reports(self):
        docs = self.root / "cls"
        rng = random.Random(1)
        vocab = list(self._kv(self.model).key_to_index)
        for label, pool in (("neg", vocab[:60]), ("pos", vocab[60:120])):
            (docs / label).mkdir(parents=True)
            for i in range(30):
                (docs / label / f"{i:03d}.txt").write_text(
                    " ".join(rng.choice(pool) for _ in range(12)), encoding="utf-8")
        reports = {}
        for rule in ("increment", "cumulative", "replay", "replay_random"):
            out = self.root / f"{rule}.json"
            subprocess.run([
                sys.executable, str(ROOT / "scripts" / "rev_chain.py"), "--tag", rule,
                "--base", str(self.model), "--rule", rule, "--epochs", "1",
                "--increments", str(self.inc1), str(self.inc2), str(self.inc3),
                "--reference", str(self.ref) + ".kv", "--classification", str(docs),
                "--scratch", str(self.root / "scratch"), "--out", str(out)],
                check=True, cwd=ROOT, capture_output=True)
            reports[rule] = json.loads(out.read_text(encoding="utf-8"))
        for rule, r in reports.items():
            self.assertTrue(r["vocabulary_matches_counting"], rule)
            self.assertEqual(len(r["updates"]), 3)
            self.assertTrue(all(u["anchors_are_base_top5000"] for u in r["updates"]))
            self.assertEqual(r["classification"]["cls"]["documents"], 60)
            self.assertEqual(len(r["classification"]["cls"]["predicted"]), 60)
        self.assertLess(reports["increment"]["fidelity"]["recall"], 1.0)
        self.assertNotIn("recovered_count", reports["increment"]["fidelity"])
        for rule in ("cumulative", "replay", "replay_random"):
            fid = reports[rule]["fidelity"]
            self.assertEqual(fid["recall"], 1.0)
            self.assertEqual(fid["recovered_count"], 2)   # slow, late (early is caught up)
            self.assertIn("movement_of_recovered_words", fid)
            self.assertIn("base_count_table", reports[rule])
        first = reports["replay"]["updates"][0]["bookkeeping"]
        control = reports["replay_random"]["updates"][0]["bookkeeping"]
        self.assertEqual(first["replay_mode"], "targeted")
        self.assertEqual(control["replay_targeted_tokens"], first["replay_tokens"])
        self.assertFalse((self.root / "scratch" / "replay").exists())   # scratch removed
        # the base itself, scored as the "no update" row
        out = self.root / "noupdate.json"
        subprocess.run([
            sys.executable, str(ROOT / "scripts" / "rev_chain.py"), "--tag", "noupdate",
            "--base", str(self.model), "--reference", str(self.ref) + ".kv",
            "--count-increments", str(self.inc1), str(self.inc2), str(self.inc3),
            "--scratch", str(self.root / "scratch"), "--out", str(out)],
            check=True, cwd=ROOT, capture_output=True)
        r = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(r["updates"], [])
        self.assertLess(r["fidelity"]["recall"], reports["increment"]["fidelity"]["recall"])
        # timing mode measures clocks only
        out = self.root / "timing.json"
        subprocess.run([
            sys.executable, str(ROOT / "scripts" / "rev_chain.py"), "--tag", "t", "--timing",
            "--base", str(self.model), "--rule", "replay", "--epochs", "1",
            "--increments", str(self.inc1), str(self.inc2),
            "--scratch", str(self.root / "scratch"), "--out", str(out)],
            check=True, cwd=ROOT, capture_output=True)
        r = json.loads(out.read_text(encoding="utf-8"))
        self.assertNotIn("fidelity", r)
        self.assertNotIn("stability_vs_base", r["updates"][0])
        self.assertGreater(r["updates"][0]["bookkeeping"]["replay_bytes"], 0)

    def test_paired_bootstrap_sees_a_real_difference_only(self):
        gold = "0" * 200 + "1" * 200
        good = "0" * 190 + "1" * 10 + "1" * 190 + "0" * 10
        bad = "0" * 120 + "1" * 80 + "1" * 120 + "0" * 80
        clear = paired_bootstrap(gold, bad, good, draws=300)
        self.assertGreater(clear["ci95"][0], 0)
        same = paired_bootstrap(gold, good, good, draws=300)
        self.assertEqual(same["ci95"], [0.0, 0.0])

    def test_classify_keeps_every_document(self):
        kv = self._kv(self.model)
        vocab = list(kv.key_to_index)
        docs = [[vocab[i % 50]] * 5 for i in range(40)] + [["غيرموجود"] * 5] * 2 \
            + [[vocab[50 + i % 50]] * 5 for i in range(40)]
        labels = ["a"] * 41 + ["b"] * 41
        result = classify(kv, docs, labels)
        self.assertEqual(result["empty_documents"], 2)
        self.assertEqual(len(result["predicted"]), 82)
        self.assertNotIn("-", result["predicted"])


if __name__ == "__main__":
    unittest.main()
