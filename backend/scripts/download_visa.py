"""Fetch and extract the VisA dataset.

    python scripts/download_visa.py [--dest C:/data/visual-inspection]

~1.9GB download plus a similar amount extracted. Deliberately kept out of the
OneDrive-synced source tree: see the path note in ``vi.config``.

Resumable, but only against a partial file this script itself wrote and left behind. That
distinction is the point of the ``.part`` staging file:

A truncated tar is not a loud failure. Two consecutive zero blocks read as end-of-archive,
so a download with a zero-hole in it opens cleanly, lists a handful of members, and
extracts them without error -- you get one object out of twelve and no indication anything
went wrong. This bit us for real: a 1.93GB file that ``tarfile`` reported as valid
contained only ``candle``, because a resume had left a gap at offset 6MB.

So: download to ``.part``, verify the byte count against Content-Length *and* verify the
archive lists a plausible number of members, and only then promote it to the real name.
A file at the final path is therefore always one that passed verification.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
TAR_NAME = "VisA_20220922.tar"
PART_SUFFIX = ".part"

# 12 objects x (train + test images + masks) plus directory entries. The real archive has
# well over 20k members; anything near 59 means the truncation described above.
MIN_EXPECTED_MEMBERS = 10_000
EXPECTED_OBJECTS = 12


def _content_length() -> int | None:
    try:
        with urllib.request.urlopen(
            urllib.request.Request(URL, method="HEAD")
        ) as resp:
            return int(resp.headers["Content-Length"])
    except (urllib.error.URLError, KeyError, TypeError, ValueError):
        return None


def download(dest: Path, *, chunk: int = 1 << 20, resume: bool = True) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / TAR_NAME
    part = dest / (TAR_NAME + PART_SUFFIX)

    if target.exists():
        print(f"{target.name} already present and verified; skipping download")
        return target

    existing = part.stat().st_size if (resume and part.exists()) else 0
    if not resume:
        part.unlink(missing_ok=True)

    req = urllib.request.Request(URL)
    if existing:
        req.add_header("Range", f"bytes={existing}-")
        print(f"resuming from {existing / 1e9:.2f} GB")

    try:
        resp = urllib.request.urlopen(req)
    except urllib.error.HTTPError as exc:
        if exc.code == 416:  # range beyond EOF: the part file is already whole
            resp = None
        else:
            raise

    if resp is not None:
        total = int(resp.headers.get("Content-Length", 0)) + existing
        # A server that ignores Range replies 200, not 206; appending then would corrupt
        # the file exactly the way this script exists to prevent.
        mode = "ab" if existing and resp.status == 206 else "wb"
        if mode == "wb":
            existing = 0

        done = existing
        with part.open(mode) as fh:
            while block := resp.read(chunk):
                fh.write(block)
                done += len(block)
                if total:
                    pct = 100 * done / total
                    print(f"\r  {done / 1e9:5.2f} / {total / 1e9:5.2f} GB ({pct:5.1f}%)", end="")
        print()

    verify(part)
    part.replace(target)
    print(f"verified and promoted to {target.name}")
    return target


def verify(path: Path) -> None:
    """Fail loudly on a truncated archive rather than silently extracting a fraction."""
    expected = _content_length()
    actual = path.stat().st_size
    if expected is not None and actual != expected:
        raise SystemExit(
            f"{path.name} is {actual:,} bytes but the server reports {expected:,}. "
            f"The download is incomplete. Delete {path.name} and re-run."
        )

    print("verifying archive…")
    try:
        with tarfile.open(path) as tf:
            names = tf.getnames()
    except tarfile.TarError as exc:
        raise SystemExit(f"{path.name} is not a readable tar archive: {exc}") from exc

    objects = {n.split("/")[0] for n in names if "/" in n}
    if len(names) < MIN_EXPECTED_MEMBERS or len(objects) < EXPECTED_OBJECTS:
        raise SystemExit(
            f"{path.name} lists only {len(names):,} members across {len(objects)} object(s), "
            f"expected >{MIN_EXPECTED_MEMBERS:,} across {EXPECTED_OBJECTS}. The archive is "
            "truncated -- a zero-gap reads as end-of-archive, so tar reports no error. "
            f"Delete {path.name} and re-run without --resume."
        )
    print(f"  {len(names):,} members across {len(objects)} objects")


def extract(tar_path: Path, dest: Path) -> Path:
    root = dest / "VisA"
    if root.is_dir() and len(list(root.iterdir())) >= EXPECTED_OBJECTS:
        print(f"{root} already extracted; skipping")
        return root
    print(f"Extracting {tar_path.name} -> {root} (several minutes)")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        # filter="data" refuses absolute paths and traversal entries. The archive is
        # trusted, but extracting 2GB of tar without it is a habit worth not forming.
        tf.extractall(root, filter="data")
    return root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=Path("C:/data/visual-inspection"))
    ap.add_argument("--keep-tar", action="store_true", help="keep the archive after extraction")
    ap.add_argument(
        "--no-resume",
        action="store_true",
        help="discard any partial file and start over (use after a corrupted download)",
    )
    args = ap.parse_args()

    tar_path = download(args.dest, resume=not args.no_resume)
    root = extract(tar_path, args.dest)

    objects = sorted(p.name for p in root.iterdir() if (p / "Data" / "Images").is_dir())
    print(f"\n{len(objects)} objects at {root}: {', '.join(objects)}")
    if len(objects) < EXPECTED_OBJECTS:
        print(f"WARNING: expected {EXPECTED_OBJECTS} objects, found {len(objects)}.")
        return 1

    if not args.keep_tar:
        tar_path.unlink(missing_ok=True)
        print(f"Removed {tar_path.name} (pass --keep-tar to retain it)")

    print(f"\nSet VI_DATA_ROOT={root} if it differs from the config default.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
