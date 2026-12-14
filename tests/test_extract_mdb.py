# -*- coding: utf-8 -*-
"""Column-selection logic for the .mdb extractor, exercised without mdbtools."""
import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "extract_mdb", Path(__file__).resolve().parents[1] / "scripts" / "extract_mdb.py"
)
extract_mdb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(extract_mdb)

BODY = "قال الشيخ إن العلم نور وإن الجهل ظلام والمعرفة خير من المال " * 12

TABLE_CSV = (
    '"id","part","page","nass"\n'
    f'"1","1","3","{BODY}"\n'
    f'"2","1","4","{BODY}"\n'
)
BOOKKEEPING_CSV = '"id","ver"\n"1","3"\n"2","3"\n'


class TestExtractMdb(unittest.TestCase):
    def setUp(self):
        self._run = extract_mdb.run
        self.addCleanup(setattr, extract_mdb, "run", self._run)

    def test_picks_the_column_with_the_most_arabic(self):
        extract_mdb.run = lambda cmd: TABLE_CSV
        column, values = extract_mdb.extract_table(Path("x.mdb"), "b")
        self.assertEqual(column, "nass")
        self.assertEqual(len(values), 2)

    def test_bookkeeping_table_is_rejected(self):
        extract_mdb.run = lambda cmd: BOOKKEEPING_CSV
        column, values = extract_mdb.extract_table(Path("x.mdb"), "meta")
        self.assertEqual((column, values), ("", []))

    def test_empty_table_is_rejected(self):
        extract_mdb.run = lambda cmd: ""
        self.assertEqual(extract_mdb.extract_table(Path("x.mdb"), "t"), ("", []))

    def test_extract_file_writes_text_and_reports_counts(self):
        import tempfile
        def fake(cmd):
            return "b\nmeta\n" if cmd[0] == "mdb-tables" else (
                TABLE_CSV if cmd[-1] == "b" else BOOKKEEPING_CSV)
        extract_mdb.run = fake
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            record = extract_mdb.extract_file(Path("mu3jam.mdb"), out)
            self.assertEqual(record["rows"], 2)
            self.assertGreater(record["arabic_chars"], 200)
            self.assertTrue((out / "mu3jam.txt").exists())
            self.assertIn("العلم", (out / "mu3jam.txt").read_text(encoding="utf-8"))

    def test_dry_run_writes_nothing(self):
        import tempfile
        extract_mdb.run = lambda cmd: "b\n" if cmd[0] == "mdb-tables" else TABLE_CSV
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "never"
            extract_mdb.extract_file(Path("x.mdb"), out, dry_run=True)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
