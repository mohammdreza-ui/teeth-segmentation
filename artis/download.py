"""Download Teeth3DS+ zips and the Teeth3DS split files from OSF.

Range requests are not supported by the OSF file server, so each file is streamed
in full, retried on failure and checked against the size and md5 published by OSF.
Three routes are tried in turn: the direct file URL, the short osf.io link, and the
component folder as a zip (the data zip is then unwrapped from it). The checksum
also catches OSF error pages that come back with HTTP 200.

    python -m artis.download --zips-dir /tmp/teeth3ds_zips --splits-dir data/splits
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import time
import zipfile
from pathlib import Path

import requests

from .config import FOLDER_ZIP_URL, GUID_URL, OSF_DATA_PARTS, SPLITS_ZIP_URL, WATERBUTLER_URL

CHUNK = 8 * 1024 * 1024


def _stream(url: str, dest: Path, expected_size: int | None) -> str:
    """Stream url into dest; return the md5 hex digest."""
    md5 = hashlib.md5()
    done = 0
    t0 = time.time()
    with requests.get(url, stream=True, timeout=(30, 300), allow_redirects=True) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                md5.update(chunk)
                done += len(chunk)
                if expected_size and done % (256 * 1024 * 1024) < CHUNK:
                    rate = done / max(time.time() - t0, 1e-6) / 1e6
                    print(f"    {done / 1e9:.2f}/{expected_size / 1e9:.2f} GB ({rate:.0f} MB/s)", flush=True)
    return md5.hexdigest()


def _unwrap(url: str, member: str, dest: Path) -> str:
    """Download a folder zip from url and copy `member` out of it into dest; return its md5."""
    wrapper = dest.with_name(dest.name + ".wrapper")
    try:
        _stream(url, wrapper, None)
        md5 = hashlib.md5()
        with zipfile.ZipFile(wrapper) as z, z.open(member) as src, open(dest, "wb") as out:
            while chunk := src.read(CHUNK):
                out.write(chunk)
                md5.update(chunk)
        return md5.hexdigest()
    finally:
        wrapper.unlink(missing_ok=True)


def download_file(urls: list[str], dest: Path, size: int | None = None, md5: str | None = None,
                  retries: int = 4, wrapped_url: str | None = None) -> Path:
    """Download to dest, trying each url in turn, then (if given) the folder zip that wraps
    a file named dest.name. Size and md5 are verified when given."""
    dest = Path(dest)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        print(f"  {dest.name}: already present, skipping")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    routes = [(u, False) for u in urls] + ([(wrapped_url, True)] if wrapped_url else [])
    for attempt in range(1, retries + 1):
        for url, wrapped in routes:
            try:
                print(f"  {dest.name}: attempt {attempt} from {url}", flush=True)
                digest = _unwrap(url, dest.name, part) if wrapped else _stream(url, part, size)
                got = part.stat().st_size
                if size is not None and got != size:
                    raise IOError(f"size mismatch: got {got}, expected {size}")
                if md5 is not None and digest != md5:
                    raise IOError(f"md5 mismatch: got {digest}, expected {md5}")
                part.rename(dest)
                return dest
            except Exception as e:  # network errors, HTTP 5xx, checksum failures
                last_err = e
                print(f"    failed: {e}", flush=True)
                part.unlink(missing_ok=True)
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"could not download {dest.name}: {last_err}")


def download_data_parts(zips_dir: Path, parts: list[int] | None = None) -> list[Path]:
    """Download the selected data parts (1-based numbers; default: all seven)."""
    zips_dir = Path(zips_dir)
    selected = [p for i, p in enumerate(OSF_DATA_PARTS, start=1) if parts is None or i in parts]
    missing = [p[4] for p in selected if not (zips_dir / p[3]).exists()]
    need = sum(missing) + (max(missing) if missing else 0)  # + room to unwrap one folder zip
    zips_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(zips_dir).free
    print(f"Downloading {len(selected)} zip(s), up to {need / 1e9:.2f} GB needed, {free / 1e9:.1f} GB free")
    if need > free:
        raise RuntimeError(f"not enough disk space in {zips_dir}")
    out = []
    for node, file_id, guid, name, size, md5 in selected:
        urls = [WATERBUTLER_URL.format(node=node, file_id=file_id), GUID_URL.format(guid=guid)]
        out.append(download_file(urls, zips_dir / name, size=size, md5=md5,
                                 wrapped_url=FOLDER_ZIP_URL.format(node=node)))
    return out


def download_splits(splits_dir: Path) -> Path:
    """Fetch the split .txt files and license.txt (~40 KB) into splits_dir."""
    splits_dir = Path(splits_dir)
    marker = splits_dir / "license.txt"
    if marker.exists():
        print("Split files already present")
        return splits_dir
    r = requests.get(SPLITS_ZIP_URL, timeout=(30, 120))
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for info in z.infolist():
            name = info.filename
            parts = Path(name).parts
            # Only plain text files, at most one folder deep, no path tricks.
            if info.is_dir() or not name.endswith(".txt") or len(parts) > 2 or ".." in parts or name.startswith("/"):
                continue
            target = splits_dir.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
    if not marker.exists():
        raise RuntimeError("license.txt missing from the OSF split archive")
    print(f"Split files saved to {splits_dir}")
    return splits_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips-dir", type=Path, help="where to put the data_part_*.zip files")
    ap.add_argument("--splits-dir", type=Path, help="where to put the Teeth3DS split files")
    ap.add_argument("--parts", type=int, nargs="*", help="data part numbers (1-7); default all")
    a = ap.parse_args()
    if a.splits_dir:
        download_splits(a.splits_dir)
    if a.zips_dir:
        download_data_parts(a.zips_dir, a.parts)
    if not (a.splits_dir or a.zips_dir):
        ap.error("nothing to do: pass --zips-dir and/or --splits-dir")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
