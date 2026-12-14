# -*- coding: utf-8 -*-
"""Verify every model in a grid was trained on the corpus and settings it claims.

`run_experiments.sh` skips any model whose file already exists, which makes it
resumable but also means a model left over from an earlier, differently
configured run is silently adopted into the grid. That is exactly how an
exploratory 395M-token model trained with 8 workers ended up occupying the
`mixed.noshakl.cbow` cell beside budget-matched, single-threaded ones.

Each model manifest records the SHA-256 of its training corpus, so the check is
exact rather than heuristic.

    python scripts/check_grid.py --models models --build build
    python scripts/check_grid.py --models models --build build --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def corpus_digests(build: Path) -> dict[str, str]:
    """Digests of every corpus that carries a build manifest."""
    return {m["output"].split("/")[-1]: m["output_sha256"]
            for m in (load(p) for p in build.glob("*.manifest.json"))
            if "output_sha256" in m}


class DigestIndex:
    """Expected digest for a corpus, whether or not it has a build manifest.

    Not every corpus is produced by ``build_corpus``: the incremental study's
    reference corpus is concatenated from the base and the increments with
    ``cat``, so it has no manifest. Treating "no manifest" as "mismatch" reports
    a correct model as broken, so a manifest-less corpus is hashed directly --
    which verifies the model against the bytes actually on disk, and is in fact
    the stronger check of the two.
    """

    def __init__(self, build: Path) -> None:
        self.build = build
        self.manifested = corpus_digests(build)
        self._hashed: dict[str, str] = {}

    def expected(self, name: str) -> tuple[str | None, str]:
        """Return (digest, source) where source explains where it came from."""
        if name in self.manifested:
            return self.manifested[name], "manifest"
        if name in self._hashed:
            return self._hashed[name], "hashed"
        path = self.build / name
        if path.is_file():
            self._hashed[name] = sha256_of(path)
            return self._hashed[name], "hashed"
        return None, "missing"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--require-deterministic", action="store_true",
                        default=True)
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero when any model fails a check")
    args = parser.parse_args()

    digests = DigestIndex(args.build)
    manifests = sorted(args.models.glob("*.model.manifest.json"))
    if not manifests:
        raise SystemExit(f"no model manifests under {args.models}")

    problems: list[str] = []
    baseline: dict | None = None
    print(f"{'model':38s} {'|V|':>9s} {'corpus':>10s} {'via':>9s} {'det':>5s} {'cfg':>5s}")

    for path in manifests:
        m = load(path)
        name = path.name.replace(".model.manifest.json", "")
        if ".v" in name:                       # incremental versions differ by design
            continue
        cfg = m.get("train_config", {})
        stated = Path(m.get("corpus", {}).get("path", "")).name
        expected, source = digests.expected(stated)
        actual = m.get("corpus", {}).get("sha256")

        corpus_ok = expected is not None and expected == actual
        det_ok = m.get("deterministic", False) or not args.require_deterministic
        if baseline is None:
            baseline = cfg
        cfg_keys = ("vector_size", "window", "min_count", "negative",
                    "epochs", "sample", "seed")
        cfg_ok = all(cfg.get(k) == baseline.get(k) for k in cfg_keys)

        mark = lambda ok: "ok" if ok else "FAIL"
        print(f"{name:38s} {m.get('vocabulary', {}).get('size', 0):>9,} "
              f"{mark(corpus_ok):>10s} {source:>9s} {mark(det_ok):>5s} {mark(cfg_ok):>5s}")

        if not corpus_ok:
            if source == "missing":
                problems.append(
                    f"{name}: its training corpus {stated} is no longer in "
                    f"{args.build}/ -- nothing to verify against")
            else:
                problems.append(
                    f"{name}: trained on a different version of {stated} than "
                    f"the one now on disk (digest from {source} does not match "
                    "the model's record; the corpus was rebuilt since)")
        if not det_ok:
            problems.append(f"{name}: workers={cfg.get('workers')} -> not reproducible")
        if not cfg_ok:
            differing = [k for k in cfg_keys if cfg.get(k) != baseline.get(k)]
            problems.append(f"{name}: hyperparameters differ from the grid: "
                            + ", ".join(differing))

    if problems:
        print("\nPROBLEMS")
        for p in problems:
            print(f"  - {p}")
        print("\nDelete the offending model files and re-run the driver; it "
              "retrains only what is missing.")
        if args.strict:
            raise SystemExit(1)
    else:
        print("\nall models consistent with the current corpora and grid settings")


if __name__ == "__main__":
    main()
