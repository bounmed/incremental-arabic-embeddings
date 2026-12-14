# -*- coding: utf-8 -*-
import json
import tempfile
import unittest
from pathlib import Path

from arabemb.build_corpus import build
from arabemb.corpus import LineSentenceCorpus, StreamingCorpus, CorpusSource
from arabemb.normalize import PRESETS, Normalizer

SAMPLE = (
    "العلم نور والجهل ظلام. طلب العلم فريضة على كل مسلم.\n"
    "العلم نور والجهل ظلام. من طلب العلم وجد الطريق.\n"
    "قال الحكيم إن العلم خير من المال؛ والمال يفنى والعلم يبقى.\n"
)


class TestCorpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.txt").write_text(SAMPLE, encoding="utf-8")
        self.addCleanup(self.tmp.cleanup)

    def test_sentence_segmentation(self):
        source = CorpusSource("a", [self.root / "a.txt"], genre="test")
        corpus = StreamingCorpus([source], Normalizer(PRESETS["noshakl"]),
                                 deduplicate=False)
        sentences = list(corpus)
        self.assertGreaterEqual(len(sentences), 5)
        self.assertTrue(all(isinstance(s, list) for s in sentences))

    def test_deduplication_drops_repeated_sentence(self):
        source = CorpusSource("a", [self.root / "a.txt"], genre="test")
        norm = Normalizer(PRESETS["noshakl"])
        with_dup = len(list(StreamingCorpus([source], norm, deduplicate=False)))
        without = len(list(StreamingCorpus([source], norm, deduplicate=True)))
        self.assertLess(without, with_dup)

    def test_corpus_is_reiterable(self):
        source = CorpusSource("a", [self.root / "a.txt"], genre="test")
        corpus = StreamingCorpus([source], Normalizer(PRESETS["noshakl"]))
        self.assertEqual(len(list(corpus)), len(list(corpus)))

    def test_build_is_idempotent_and_writes_manifest(self):
        spec = self.root / "spec.json"
        spec.write_text(json.dumps({
            "root": ".", "sources": [
                {"name": "a", "genre": "test", "license": "test",
                 "paths": ["a.txt"]}]
        }), encoding="utf-8")
        out = self.root / "out.txt"

        first = build(spec, out, preset="noshakl")
        second = build(spec, out, preset="noshakl")
        # The original prepare.py opened the output in append mode, so a second
        # run silently doubled the corpus.
        self.assertEqual(first["tokens"], second["tokens"])
        self.assertEqual(first["output_sha256"], second["output_sha256"])

        manifest = json.loads(
            (self.root / "out.txt.manifest.json").read_text(encoding="utf-8"))
        self.assertIn("normalizer", manifest)
        self.assertEqual(manifest["preset"], "noshakl")

    def test_line_sentence_corpus_limit(self):
        out = self.root / "lines.txt"
        out.write_text("a b c\nd e f\ng h i\n", encoding="utf-8")
        self.assertEqual(len(list(LineSentenceCorpus(out, limit=2))), 2)


if __name__ == "__main__":
    unittest.main()


class TestSpecValidation(unittest.TestCase):
    """Regression tests: a spec that matches nothing must fail, not write 0 tokens."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.root / "nested").mkdir()
        (self.root / "nested" / "a.txt").write_text(SAMPLE, encoding="utf-8")
        (self.root / "specs").mkdir()

    def _spec(self, payload) -> Path:
        path = self.root / "specs" / "s.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_missing_required_source_raises(self):
        from arabemb.build_corpus import CorpusSpecError
        spec = self._spec({"root": "..", "sources": [
            {"name": "ghost", "paths": ["nowhere/*.txt"]}]})
        with self.assertRaises(CorpusSpecError):
            build(spec, self.root / "out.txt")
        self.assertFalse((self.root / "out.txt").exists())

    def test_optional_source_only_warns(self):
        spec = self._spec({"root": "..", "sources": [
            {"name": "real",  "paths": ["nested/a.txt"]},
            {"name": "ghost", "paths": ["nowhere/*.txt"], "optional": True}]})
        manifest = build(spec, self.root / "out.txt")
        self.assertGreater(manifest["tokens"], 0)
        self.assertEqual([s["name"] for s in manifest["sources"]], ["real"])

    def test_root_is_relative_to_the_spec_file_not_cwd(self):
        spec = self._spec({"root": "..", "sources": [
            {"name": "real", "paths": ["nested/a.txt"]}]})
        manifest = build(spec, self.root / "out.txt")
        self.assertGreater(manifest["sentences"], 0)

    def test_bad_root_raises(self):
        from arabemb.build_corpus import CorpusSpecError
        spec = self._spec({"root": "../../does-not-exist", "sources": [
            {"name": "real", "paths": ["a.txt"]}]})
        with self.assertRaises(CorpusSpecError):
            build(spec, self.root / "out.txt")

    def test_literal_path_with_space_resolves(self):
        (self.root / "dir with space").mkdir()
        (self.root / "dir with space" / "b.txt").write_text(SAMPLE, encoding="utf-8")
        spec = self._spec({"root": "..", "sources": [
            {"name": "spaced", "paths": ["dir with space/b.txt"]}]})
        manifest = build(spec, self.root / "out.txt")
        self.assertGreater(manifest["tokens"], 0)
