# -*- coding: utf-8 -*-
"""Checkpointing and resume: a long run must survive being killed."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from arabemb import train as T

WORDS = ["العلم", "نور", "الجهل", "ظلام", "الكتاب", "المعرفة",
         "الحكمة", "اللسان", "المعجم", "الكلمة", "المعنى", "الشاعر"]


def write_corpus(path: Path, n: int = 2000, seed: int = 7) -> None:
    rng = random.Random(seed)
    path.write_text(
        "\n".join(" ".join(rng.choice(WORDS) for _ in range(10)) for _ in range(n)),
        encoding="utf-8",
    )


class TestResumeAlpha(unittest.TestCase):
    def test_schedule_is_linear_and_bounded(self):
        cfg = T.TrainConfig(alpha=0.025, min_alpha=1e-4, epochs=5)
        values = [T.resume_alpha(cfg, i) for i in range(6)]
        self.assertAlmostEqual(values[0], cfg.alpha)
        self.assertAlmostEqual(values[5], cfg.min_alpha)
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))

    def test_completed_beyond_schedule_clamps(self):
        cfg = T.TrainConfig(epochs=3)
        self.assertEqual(T.resume_alpha(cfg, 99), cfg.min_alpha)


class TestCheckpointPaths(unittest.TestCase):
    def test_naming_is_stable(self):
        out = Path("models/m.model")
        ckpt = T.checkpoint_path(out)
        self.assertEqual(ckpt.name, "m.model.ckpt")
        self.assertEqual(T.progress_path(ckpt).name, "m.model.ckpt.progress.json")


class TestKillAndResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.corpus = self.root / "c.txt"
        write_corpus(self.corpus)
        self.cfg = T.TrainConfig(vector_size=32, min_count=2, epochs=4, sample=0)

    def test_resume_without_checkpoint_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            T.train(self.corpus, self.root / "m.model", self.cfg, resume=True)

    def test_interrupted_run_leaves_a_resumable_checkpoint(self):
        out = self.root / "m.model"
        original = T.EpochCheckpoint.on_epoch_end

        class Killed(Exception):
            pass

        def kill_after_two(self_, model):
            original(self_, model)
            if self_.completed >= 2:
                raise Killed
        T.EpochCheckpoint.on_epoch_end = kill_after_two
        try:
            with self.assertRaises(Killed):
                T.train(self.corpus, out, self.cfg)
        finally:
            T.EpochCheckpoint.on_epoch_end = original

        ckpt = T.checkpoint_path(out)
        self.assertTrue(ckpt.exists(), "checkpoint should survive the kill")
        self.assertFalse(out.exists(), "no final model on an interrupted run")
        progress = json.loads(T.progress_path(ckpt).read_text(encoding="utf-8"))
        self.assertEqual(progress["epochs_completed"], 2)

        manifest = T.train(self.corpus, out, self.cfg, resume=True)
        self.assertTrue(manifest["resumed_from_checkpoint"])
        self.assertEqual(manifest["epochs_completed_before_resume"], 2)
        self.assertTrue(out.exists())
        self.assertFalse(ckpt.exists(), "checkpoint cleared after success")
        self.assertFalse(T.progress_path(ckpt).exists())

    def test_checkpoint_every_disables_intermediate_saves(self):
        out = self.root / "n.model"
        T.train(self.corpus, out, self.cfg, checkpoint_every=10**9)
        self.assertTrue(out.exists())
        self.assertFalse(T.checkpoint_path(out).exists())


if __name__ == "__main__":
    unittest.main()


class TestCheckpointSidecars(unittest.TestCase):
    """Regression: gensim splits big arrays into .npy sidecars.

    Renaming only the pickle leaves a checkpoint that cannot be loaded and
    orphans the array files, which for a fastText model is 2.4 GB apiece.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        # Large enough that gensim exceeds its 10 MB sep_limit and splits.
        rng = random.Random(3)
        vocab = [f"w{i}" for i in range(60000)]
        self.corpus = self.root / "c.txt"
        self.corpus.write_text(
            "\n".join(" ".join(rng.choice(vocab) for _ in range(10))
                      for _ in range(20000)),
            encoding="utf-8")
        self.cfg = T.TrainConfig(vector_size=300, min_count=1, epochs=2,
                                 sample=0)

    def test_checkpoint_with_sidecars_is_loadable(self):
        out = self.root / "m.model"
        original = T.EpochCheckpoint.on_epoch_end

        class Killed(Exception):
            pass

        def kill_after_one(self_, model):
            original(self_, model)
            raise Killed
        T.EpochCheckpoint.on_epoch_end = kill_after_one
        try:
            with self.assertRaises(Killed):
                T.train(self.corpus, out, self.cfg)
        finally:
            T.EpochCheckpoint.on_epoch_end = original

        ckpt = T.checkpoint_path(out)
        sidecars = [p for p in T.checkpoint_parts(ckpt) if p.suffix == ".npy"]
        self.assertTrue(sidecars, "this fixture must produce .npy sidecars")
        for part in T.checkpoint_parts(ckpt):
            self.assertNotIn(".tmp", part.name, f"orphaned temp file: {part.name}")

        from gensim.models import Word2Vec
        Word2Vec.load(str(ckpt))          # would raise FileNotFoundError before

    def test_successful_run_leaves_no_checkpoint_files(self):
        out = self.root / "n.model"
        T.train(self.corpus, out, self.cfg)
        leftovers = list(self.root.glob("*.ckpt*"))
        self.assertEqual(leftovers, [], f"leftover checkpoint files: {leftovers}")

    def test_resume_works_with_sidecars(self):
        out = self.root / "r.model"
        original = T.EpochCheckpoint.on_epoch_end

        class Killed(Exception):
            pass

        def kill_after_one(self_, model):
            original(self_, model)
            raise Killed
        T.EpochCheckpoint.on_epoch_end = kill_after_one
        try:
            with self.assertRaises(Killed):
                T.train(self.corpus, out, self.cfg)
        finally:
            T.EpochCheckpoint.on_epoch_end = original

        manifest = T.train(self.corpus, out, self.cfg, resume=True)
        self.assertTrue(manifest["resumed_from_checkpoint"])
        self.assertEqual(list(self.root.glob("*.ckpt*")), [])
