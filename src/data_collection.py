"""Safely download the pinned public Kaggle dataset without overwriting existing data."""

from __future__ import annotations

import argparse
import base64
import logging
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence

from src.kaggle_data import DEFAULT_ARCHIVE

KAGGLE_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "ahmedshahriarsakib/usa-real-estate-dataset?datasetVersionNumber=25"
)
LOGGER = logging.getLogger(__name__)


def verify_dataset_archive(path: Path) -> tuple[str, int]:
    """Verify ZIP integrity and the expected CSV member without extracting it."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {path}")
    with zipfile.ZipFile(path) as archive:
        csv_files = [
            member
            for member in archive.infolist()
            if not member.is_dir() and member.filename.lower().endswith(".csv")
        ]
        if len(csv_files) != 1:
            raise ValueError(f"Expected one CSV member; found {len(csv_files)}")
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Dataset archive failed CRC verification: {bad_member}")
        return csv_files[0].filename, csv_files[0].file_size


def download_dataset(
    destination: Path = DEFAULT_ARCHIVE,
    *,
    timeout_seconds: int = 120,
) -> Path:
    """Download only if the destination is absent; validate before atomic placement."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        member, size = verify_dataset_archive(destination)
        LOGGER.info(
            "Using existing verified archive %s (%s, %s bytes); not overwriting",
            destination,
            member,
            size,
        )
        return destination

    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if bool(username) != bool(key):
        raise ValueError(
            "Set both KAGGLE_USERNAME and KAGGLE_KEY, or leave both unset for public access"
        )
    headers = {"User-Agent": "USA-House-Price-Prediction/1.0"}
    if username and key:
        token = base64.b64encode(f"{username}:{key}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {token}"

    temporary = destination.with_name(destination.name + ".download")
    created_temporary = False
    try:
        request = urllib.request.Request(KAGGLE_DOWNLOAD_URL, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            with temporary.open("xb") as output:
                created_temporary = True
                shutil.copyfileobj(response, output)
        verify_dataset_archive(temporary)
        temporary.replace(destination)
    except Exception:
        if created_temporary and temporary.exists():
            temporary.unlink()
        raise

    LOGGER.info("Downloaded and verified Kaggle dataset archive to %s", destination)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    path = download_dataset(args.output, timeout_seconds=args.timeout)
    member, size = verify_dataset_archive(path)
    print(f"Verified {member}: {size:,} uncompressed bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
