# -*- coding: utf-8 -*-
"""Extract Arabic text from Shamela-style Microsoft Access (.mdb) lexica.

``data/maajims/`` holds 47 ``.mdb`` files rather than text, so the ``maajim``
source in the corpus specs resolves to nothing until this script has run.

Requires ``mdbtools`` (``mdb-tables``, ``mdb-export``):

    sudo apt install mdbtools          # Debian / Ubuntu
    brew install mdbtools              # macOS

Usage
-----
    python scripts/extract_mdb.py --src ../data/maajims --out ../data/maajims_txt
    python scripts/extract_mdb.py --src ../data/maajims --out ../data/maajims_txt --dry-run

Shamela books store their body text in a table (commonly ``b``) with a long
text column (commonly ``nass``) plus short bookkeeping columns. Rather than
hard-coding those names -- which vary across the collection -- each table is
exported and the column carrying the most Arabic characters is selected, with
the runner-up ratio reported so a wrong pick is visible rather than silent.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger("extract_mdb")

RE_ARABIC = re.compile(r"[ؠ-ي]")
MIN_ARABIC_CHARS = 200          # a table below this is bookkeeping, not text
csv.field_size_limit(1 << 27)


def require_mdbtools() -> None:
    missing = [t for t in ("mdb-tables", "mdb-export") if not shutil.which(t)]
    if missing:
        raise SystemExit(
            f"missing {', '.join(missing)}. Install mdbtools:\n"
            "  Debian/Ubuntu: sudo apt install mdbtools\n"
            "  macOS:         brew install mdbtools"
        )


def run(cmd: list[str]) -> str:
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", "replace").strip())
    return result.stdout.decode("utf-8", "replace")


def tables(mdb: Path) -> list[str]:
    return [t for t in run(["mdb-tables", "-1", str(mdb)]).split("\n") if t.strip()]


def arabic_chars(text: str) -> int:
    return len(RE_ARABIC.findall(text))


def extract_table(mdb: Path, table: str) -> tuple[str, list[str]]:
    """Return (chosen column name, its values) for one table."""
    raw = run(["mdb-export", "-D", "%Y-%m-%d", str(mdb), table])
    reader = csv.reader(io.StringIO(raw))
    try:
        header = next(reader)
    except StopIteration:
        return "", []
    columns: list[list[str]] = [[] for _ in header]
    for row in reader:
        for i, cell in enumerate(row[: len(header)]):
            columns[i].append(cell)

    scores = [arabic_chars("".join(col)) for col in columns]
    if not scores or max(scores) < MIN_ARABIC_CHARS:
        return "", []
    best = scores.index(max(scores))
    ordered = sorted(scores, reverse=True)
    runner_up = ordered[1] if len(ordered) > 1 else 0
    log.debug(
        "  %s.%s: %d Arabic chars (next best column: %d)",
        table, header[best], scores[best], runner_up,
    )
    return header[best], columns[best]


def extract_file(mdb: Path, out_dir: Path, dry_run: bool = False) -> dict:
    record = {"source": mdb.name, "tables": [], "rows": 0, "arabic_chars": 0}
    pieces: list[str] = []
    for table in tables(mdb):
        try:
            column, values = extract_table(mdb, table)
        except RuntimeError as exc:
            log.warning("  table %r failed: %s", table, exc)
            continue
        if not values:
            continue
        record["tables"].append({"table": table, "column": column,
                                 "rows": len(values)})
        record["rows"] += len(values)
        pieces.extend(v for v in values if v.strip())

    text = "\n".join(pieces)
    record["arabic_chars"] = arabic_chars(text)
    if not dry_run and text:
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / (mdb.stem + ".txt")
        target.write_text(text, encoding="utf-8")
        record["output"] = target.name
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True,
                        help="directory containing .mdb files")
    parser.add_argument("--out", type=Path, required=True,
                        help="directory to write .txt files into")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be extracted, write nothing")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        format="%(levelname)s: %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )
    require_mdbtools()

    files = sorted(args.src.glob("*.mdb"))
    if not files:
        raise SystemExit(f"no .mdb files under {args.src}")

    records, failed = [], []
    for i, mdb in enumerate(files, 1):
        log.info("[%d/%d] %s", i, len(files), mdb.name)
        try:
            record = extract_file(mdb, args.out, dry_run=args.dry_run)
        except Exception as exc:                       # noqa: BLE001 - reported
            log.error("  failed: %s", exc)
            failed.append({"source": mdb.name, "error": str(exc)})
            continue
        if record["arabic_chars"] == 0:
            log.warning("  no Arabic text found - skipped")
        records.append(record)

    total = sum(r["arabic_chars"] for r in records)
    log.info("extracted %.1f M Arabic characters from %d/%d files",
             total / 1e6, len([r for r in records if r["arabic_chars"]]), len(files))
    if failed:
        log.warning("%d file(s) failed; see the manifest", len(failed))

    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "extraction_manifest.json").write_text(
            json.dumps({"files": records, "failed": failed,
                        "total_arabic_chars": total},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log.info("manifest: %s", args.out / "extraction_manifest.json")


if __name__ == "__main__":
    sys.exit(main())
