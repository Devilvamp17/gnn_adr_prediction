"""Fetch the raw public files into ``data/``.

Usage::

    python -m adr.data.download --root data            # the graph sources
    python -m adr.data.download --root data --list     # just print what is needed
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from adr.data.sources import PATIENT_SOURCES, SIDER_SOURCES, SOURCES, Source

_CHUNK = 1 << 20


def download(source: Source, root: Path, force: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    target = root / source.filename
    if target.exists() and not force:
        print(f"[skip] {target} already present ({target.stat().st_size / 1e6:.1f} MB)")
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    print(f"[get ] {source.url}")
    with urllib.request.urlopen(source.url) as response, tmp.open("wb") as fh:
        shutil.copyfileobj(response, fh, _CHUNK)
    tmp.replace(target)
    print(f"[done] {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument("--list", action="store_true", help="print the sources and exit")
    parser.add_argument(
        "--sider",
        action="store_true",
        help="also try SIDER's own files (their host has been offline)",
    )
    parser.add_argument(
        "--patient",
        action="store_true",
        help="also fetch the FAERS quarter used by the patient-conditioned model",
    )
    parser.add_argument("--checksums", action="store_true", help="print sha256 of each file")
    args = parser.parse_args(argv)

    wanted = dict(SOURCES)
    if args.sider:
        wanted.update(SIDER_SOURCES)
    if args.patient:
        wanted.update(PATIENT_SOURCES)

    if args.list:
        for source in wanted.values():
            print(f"{source.filename}\n    {source.description}\n    {source.url}")
            if source.note:
                print(f"    note: {source.note}")
        return 0

    failures: list[tuple[str, str]] = []
    for source in wanted.values():
        try:
            path = download(source, args.root, force=args.force)
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append((source.filename, str(exc)))
            print(f"[fail] {source.filename}: {exc}", file=sys.stderr)
            continue
        if args.checksums:
            print(f"[hash] {path.name} {sha256(path)}")

    if failures:
        print(
            "\nSome files could not be fetched. These are academic mirrors that "
            "go offline from time to time; retry later or fetch them by hand into "
            "the data directory.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
