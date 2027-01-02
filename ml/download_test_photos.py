"""
Download the test photos from outside PlantVillage.

Usage (from the repository root):
    python ml/download_test_photos.py --out data/test_photos
"""
import argparse
import csv
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

LISTS = Path(__file__).parent / "splits"
PLANTDOC = ("https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/"
            "5467f6012d78d1c446145d5f582da6096f852ae8/")
HEADERS = {"User-Agent": "Plant-Disease-Detector student project"}
ATTEMPTS = 3


def read_list(name):
    with open(LISTS / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def field_path(folder, number):
    return Path(folder) / "field" / f"{number:03}.jpg"


def out_of_scope_path(folder, number):
    return Path(folder) / "out_of_scope" / f"{number:03}.jpg"


def is_photo(path):
    try:
        with Image.open(path) as image:
            image.load()
        return True
    except OSError:
        return False


def download(task):
    """Return the address if the photo could not be downloaded."""
    url, path = task
    for attempt in range(ATTEMPTS):
        if is_photo(path):
            return None
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        except OSError:
            time.sleep(2 * (attempt + 1))
    return None if is_photo(path) else url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    tasks = [(PLANTDOC + urllib.parse.quote(row["plantdoc_file"]),
              field_path(args.out, number))
             for number, row in enumerate(read_list("field_photos.csv"), start=1)]
    tasks += [(row["url"], out_of_scope_path(args.out, number))
              for number, row in enumerate(read_list("out_of_scope_photos.csv"), start=1)]
    for _, path in tasks:
        path.parent.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(4) as pool:
        failed = [url for url in pool.map(download, tasks) if url]

    print(f"{len(tasks) - len(failed)} of {len(tasks)} photos are ready in {args.out}")
    if failed:
        raise SystemExit("Could not download:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
