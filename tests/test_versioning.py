# -*- coding: utf-8 -*-
"""Version naming: tags must not compound across successive updates."""
import importlib.util
import unittest
from pathlib import Path

from arabemb.incremental import version_root, versioned_path

_spec = importlib.util.spec_from_file_location(
    "fix_version_names",
    Path(__file__).resolve().parents[1] / "scripts" / "fix_version_names.py")
fixer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixer)

BASE = Path("models/lexicon.noshakl.cbow.model")


class TestVersionRoot(unittest.TestCase):
    def test_unversioned_name_is_unchanged(self):
        self.assertEqual(version_root(BASE), BASE)

    def test_single_and_compound_tags_are_stripped(self):
        for name in ("lexicon.noshakl.cbow.v2.model",
                     "lexicon.noshakl.cbow.v2.v3.model",
                     "lexicon.noshakl.cbow.v2.v3.v4.model"):
            self.assertEqual(version_root(Path("models") / name), BASE)


class TestVersionedPath(unittest.TestCase):
    def test_chain_does_not_compound(self):
        """The exact failure: v2 -> v2.v3 -> v2.v3.v4."""
        path, names = BASE, []
        for version in (2, 3, 4):
            path = versioned_path(path, version)
            names.append(path.name)
        self.assertEqual(names, ["lexicon.noshakl.cbow.v2.model",
                                 "lexicon.noshakl.cbow.v3.model",
                                 "lexicon.noshakl.cbow.v4.model"])

    def test_matches_what_the_driver_script_composes(self):
        # run_experiments.sh builds "$MODELS/<stem>.v$((slice+1)).model"
        for slice_ in (1, 2, 3):
            expected = f"lexicon.noshakl.cbow.v{slice_ + 1}.model"
            self.assertEqual(versioned_path(BASE, slice_ + 1).name, expected)

    def test_recovers_from_an_already_compounded_input(self):
        self.assertEqual(
            versioned_path(Path("models/x.cbow.v2.v3.model"), 4).name,
            "x.cbow.v4.model")


class TestNameFixer(unittest.TestCase):
    def test_all_gensim_parts_are_renamed_consistently(self):
        parts = ["", ".kv", ".kv.vectors.npy", ".syn1neg.npy",
                 ".wv.vectors.npy", ".manifest.json"]
        for suffix in parts:
            src = f"lexicon.noshakl.cbow.v2.v3.model{suffix}"
            self.assertEqual(fixer.corrected_name(src),
                             f"lexicon.noshakl.cbow.v3.model{suffix}")

    def test_correct_names_are_left_alone(self):
        for name in ("news.shakl.sg.model", "lexicon.noshakl.cbow.v2.model",
                     "mixed.noshakl.cbow.model.kv.vectors.npy"):
            self.assertIsNone(fixer.corrected_name(name))

    def test_keeps_the_last_version_tag(self):
        self.assertEqual(fixer.corrected_name("x.v2.v3.v4.model"), "x.v4.model")


if __name__ == "__main__":
    unittest.main()


_spec_cg = importlib.util.spec_from_file_location(
    "check_grid",
    Path(__file__).resolve().parents[1] / "scripts" / "check_grid.py")
check_grid = importlib.util.module_from_spec(_spec_cg)
_spec_cg.loader.exec_module(check_grid)


class TestDigestIndex(unittest.TestCase):
    """A corpus without a build manifest must be hashed, not called a mismatch.

    The incremental reference corpus is built with `cat`, so it has no
    manifest; treating that as a digest mismatch reported a correct model as
    broken.
    """

    def setUp(self):
        import hashlib, json, tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.build = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.build / "built.txt").write_text("a b c\n", encoding="utf-8")
        self.built_sha = hashlib.sha256(
            (self.build / "built.txt").read_bytes()).hexdigest()
        (self.build / "built.txt.manifest.json").write_text(json.dumps(
            {"output": "build/built.txt", "output_sha256": self.built_sha}),
            encoding="utf-8")
        (self.build / "concatenated.txt").write_text("d e f\n", encoding="utf-8")
        self.cat_sha = hashlib.sha256(
            (self.build / "concatenated.txt").read_bytes()).hexdigest()

    def test_manifested_corpus_uses_the_manifest(self):
        digest, source = check_grid.DigestIndex(self.build).expected("built.txt")
        self.assertEqual((digest, source), (self.built_sha, "manifest"))

    def test_manifestless_corpus_is_hashed_from_disk(self):
        digest, source = check_grid.DigestIndex(self.build).expected(
            "concatenated.txt")
        self.assertEqual((digest, source), (self.cat_sha, "hashed"))

    def test_absent_corpus_is_reported_as_missing(self):
        digest, source = check_grid.DigestIndex(self.build).expected("gone.txt")
        self.assertIsNone(digest)
        self.assertEqual(source, "missing")

    def test_hashing_is_cached(self):
        index = check_grid.DigestIndex(self.build)
        index.expected("concatenated.txt")
        (self.build / "concatenated.txt").write_text("changed\n", encoding="utf-8")
        self.assertEqual(index.expected("concatenated.txt")[0], self.cat_sha)
