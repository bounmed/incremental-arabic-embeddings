# -*- coding: utf-8 -*-
"""Remove orphaned checkpoint files left by the pre-fix EpochCheckpoint.

The old callback renamed only the pickle, so every ``*.ckpt.tmp.*.npy`` array
it wrote stayed on disk forever -- ~200 MB per Word2Vec model and ~2.6 GB per
fastText model.

Safety rules:
  * a checkpoint is removed only when the FINAL model file exists beside it,
    so a run still in progress is never touched;
  * ``--dry-run`` (the default) reports and deletes nothing.

    python scripts/clean_checkpoints.py --models models            # report
    python scripts/clean_checkpoints.py --models models --delete   # remove
"""

from __future__ import annotations

import argparse
from pathlib import Path


def final_model_of(part: Path) -> Path:
    """models/x.model.ckpt.tmp.wv.vectors.npy -> models/x.model"""
    name = part.name
    cut = name.find(".ckpt")
    return part.with_name(name[:cut]) if cut != -1 else part


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--delete", action="store_true",
                        help="actually remove the files (default: dry run)")
    args = parser.parse_args()

    removable, skipped, freed, held = [], [], 0, 0
    for part in sorted(args.models.glob("*.ckpt*")):
        size = part.stat().st_size
        if final_model_of(part).exists():
            removable.append(part)
            freed += size
        else:
            skipped.append(part)
            held += size

    for part in removable:
        print(f"  {'removing' if args.delete else 'would remove'}  {part.name}")
        if args.delete:
            part.unlink()
    for part in skipped:
        print(f"  keeping (model not finished)  {part.name}")

    print(f"\n{freed / 1e9:.2f} GB {'freed' if args.delete else 'recoverable'}"
          f" from {len(removable)} file(s)")
    if skipped:
        print(f"{held / 1e9:.2f} GB held by {len(skipped)} file(s) belonging to "
              "a run still in progress")
    if removable and not args.delete:
        print("\nre-run with --delete to remove them")


if __name__ == "__main__":
    main()
