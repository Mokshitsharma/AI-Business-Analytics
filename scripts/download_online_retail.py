"""
Download the UCI "Online Retail II" workbook (real UK online shop, December 2009 - December 2011, CC BY 4.0).

Run:  python scripts/download_online_retail.py
Writes data/raw/online_retail_II.xlsx. The folder is git-ignored: the raw data is never committed.
"""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
WORKBOOK = "online_retail_II.xlsx"
TARGET = Path(__file__).parents[1] / "data/raw" / WORKBOOK


def main() -> None:
    if not TARGET.exists():
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=300) as answer:
            archive = zipfile.ZipFile(io.BytesIO(answer.read()))
        if WORKBOOK not in archive.namelist():
            sys.exit(f"{WORKBOOK} is not in the archive: {archive.namelist()}")
        content = archive.read(WORKBOOK)  # zipfile checks the CRC while reading
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        part = TARGET.with_suffix(".part")
        part.write_bytes(content)
        part.replace(TARGET)
    print(f"{TARGET} sha256 {hashlib.sha256(TARGET.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
