# -*- coding: utf-8 -*-
"""Rename models whose version tags compounded (``x.v2.v3.model`` -> ``x.v3.model``).

An earlier `arabemb.incremental` named each version from the *previous file*
instead of the unversioned root, so the third update produced
``model.v2.v3.model`` while the driver script looked for ``model.v3.model``.
The models themselves are correct -- only the names are wrong.

gensim splits large arrays into ``<file>.<attr>.npy`` sidecars and re-derives
those names from the path passed to ``load()``, so every part must move
together; renaming the pickle alone produces a model that cannot be loaded.

    python scripts/fix_version_names.py --models models            # report
    python scripts/fix_version_names.py --models models --apply    # rename
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RE_COMPOUND = re.compile(r"^(?P<root>.+?)(?P<versions>(?:\.v\d+){2,})(?P<rest>\..*)$")


def corrected_name(name: str) -> str | None:
    """``a.b.v2.v3.model.kv`` -> ``a.b.v3.model.kv``; None when already fine."""
    match = RE_COMPOUND.match(name)
    if not match:
        return None
    last = match.group("versions").split(".")[-1]     # highest / most recent
    return f"{match.group('root')}.{last}{match.group('rest')}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--apply", action="store_true",
                        help="perform the renames (default: report only)")
    args = parser.parse_args()

    planned: list[tuple[Path, Path]] = []
    for path in sorted(args.models.iterdir()):
        new = corrected_name(path.name)
        if new:
            planned.append((path, path.with_name(new)))

    if not planned:
        print("nothing to fix")
        return

    clashes = [dst for _, dst in planned if dst.exists()]
    for src, dst in planned:
        flag = "  !! TARGET EXISTS" if dst.exists() else ""
        print(f"  {src.name}\n    -> {dst.name}{flag}")
    if clashes:
        raise SystemExit(f"\n{len(clashes)} target name(s) already exist; "
                         "resolve by hand rather than overwriting")

    if not args.apply:
        print(f"\n{len(planned)} file(s) would be renamed; re-run with --apply")
        return

    for src, dst in planned:
        src.rename(dst)
    # The manifest records its own path; keep it truthful.
    for _, dst in planned:
        if dst.name.endswith(".manifest.json"):
            data = json.loads(dst.read_text(encoding="utf-8"))
            data["model_file"] = str(dst).replace(".manifest.json", "")
            dst.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"\nrenamed {len(planned)} file(s)")


if __name__ == "__main__":
    main()
