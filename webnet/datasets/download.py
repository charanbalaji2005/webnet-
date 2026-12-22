"""Resumable HTTP downloads with checksums and a version manifest."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..utils import read_json, sha256_file, write_json


def download(url: str, dest: str | Path, retries: int = 5, timeout: float = 60.0, chunk: int = 1 << 20) -> Path:
    """Download ``url`` to ``dest``, resuming a partial ``.part`` file with HTTP Range."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with httpx.stream("GET", url, headers=headers, timeout=timeout, follow_redirects=True) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for block in r.iter_bytes(chunk):
                        f.write(block)
            break
        except (httpx.HTTPError, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(min(2**attempt, 30))
    part.rename(dest)
    return dest


def record_version(manifest: str | Path, name: str, files: list[Path], source: str, license: str) -> dict:
    """Append/replace a dataset entry (sha256, size, time) in a JSON manifest."""
    manifest = Path(manifest)
    data = read_json(manifest) if manifest.exists() else {}
    entry = {
        "source": source,
        "license": license,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "files": [{"path": str(f), "sha256": sha256_file(f), "bytes": f.stat().st_size} for f in files],
    }
    data[name] = entry
    write_json(manifest, data)
    return entry
