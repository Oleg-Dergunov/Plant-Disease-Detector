"""
Split PlantVillage into train / val / test (70/15/15).

All photos of one leaf go to the same set. Otherwise the model is tested on
leaves it has already seen, and the accuracy looks better than it really is.

For some photos the leaf is unknown. They are grouped by camera frame number,
and photos too close to another set are left out (set = "unused").

Usage (from the repository root):
    python ml/make_split.py --data "../PlantVilage Images"

Output (both files are committed to Git):
    ml/splits/split.csv         class, file, leaf group and set of every photo
    ml/splits/class_counts.csv  number of photos per class in each set
"""
import argparse
import csv
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}

# For photos without a leaf ID (camera frame numbers)
BLOCK = 20  # group size
GAP = 10    # minimum distance between photos of different sets

# Which photo shows which leaf. Published by the PlantVillage authors;
# the address points to one fixed version of their repository.
LEAF_MAP_URL = (
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/"
    "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf_grouping/leaf-map.json"
)

# This class has a different name in the leaf map
MAP_CLASS_NAMES = {"Apple___Black_rot": "Apple_Frogeye Spot"}


def load_leaf_map(path):
    """Read the leaf map, downloading it on the first run."""
    if not path.exists():
        print("Downloading the leaf map...")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(LEAF_MAP_URL, timeout=60) as response:
            path.write_bytes(response.read())
    return json.loads(path.read_text(encoding="utf-8"))


def photo_name(filename):
    """'<random id>___RS_HL 0003 copy 2.JPG' -> 'rs_hl 0003'"""
    name = filename.split("___", 1)[-1].rsplit(".", 1)[0].lower().strip()
    # "copy" files are other crops of the same photo, so they belong together
    return re.sub(r"\s*copy\s*\d*$", "", name)


def frame_number(filename):
    """'<random id>___RS_NLB 4121.JPG' -> ('rs_nlb', 4121)"""
    match = re.match(r"(.*?)\s*(\d+)$", photo_name(filename))
    return (match.group(1), int(match.group(2))) if match else None


def leaf_group(class_name, filename, leaf_map):
    """Return (group, how it was found). Photos of one group stay together."""
    name = photo_name(filename)

    # 1. The leaf map knows this photo.
    #    Target spot photos have a slightly different name there.
    map_name = name.replace("com.g_tgs_fl", "com.g_fl")
    map_class = MAP_CLASS_NAMES.get(class_name, class_name)
    for leaf in leaf_map.get(map_name, []):
        if leaf.split(":::")[0] == map_class:
            return f"leaf {leaf.split(':::')[1]}", "leaf map"

    # 2. The leaf number is in the file name: "gh_hl leaf 259.1" is leaf 259
    match = re.match(r"(.+ leaf \d+)", name)
    if match:
        return match.group(1), "file name"

    # 3. Leaf unknown. Photos of one leaf were taken one after another, so
    #    neighbouring frame numbers are kept together. This is approximate,
    #    so find_unused() also leaves a gap between the sets.
    if frame := frame_number(filename):
        series, number = frame
        return f"{series} block {number // BLOCK}", "frame number"

    return name, "single photo"


def split_class(groups, rng):
    """Give each leaf group of one class to train, val or test."""
    total = sum(len(files) for files in groups.values())
    missing = {s: total * ratio for s, ratio in RATIOS.items()}

    names = sorted(groups)
    rng.shuffle(names)
    # Large groups first, so that small ones can even out the proportions
    names.sort(key=lambda name: len(groups[name]), reverse=True)

    result = {}
    for name in names:
        # The set that is furthest from its target, relative to its size
        target = max(RATIOS, key=lambda s: missing[s] / RATIOS[s])
        result[name] = target
        missing[target] -= len(groups[name])
    return result


def find_unused(files, file_sets):
    """
    Find photos that may show the same leaf as a photo in another set.

    files: photos of one class whose leaf is unknown. A train photo is left out
    if val or test has a photo within GAP frames, a val photo if test has one.
    Test photos are always kept.
    """
    frames = defaultdict(set)
    for name in files:
        frames[file_sets[name]].add(frame_number(name))

    protected = {"train": frames["val"] | frames["test"],
                 "val": frames["test"],
                 "test": set()}
    unused = set()
    for name in files:
        series, number = frame_number(name)
        near = {(series, number + d) for d in range(-GAP, GAP + 1)}
        if near & protected[file_sets[name]]:
            unused.add(name)
    return unused


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path,
                        help="folder with one subfolder per class")
    parser.add_argument("--leaf-map", type=Path, default=Path("data/leaf-map.json"))
    parser.add_argument("--out", type=Path, default=Path("ml/splits"))
    args = parser.parse_args()

    class_dirs = sorted((d for d in args.data.iterdir() if d.is_dir()),
                        key=lambda d: d.name)
    if len(class_dirs) != 38:
        parser.error(f"expected 38 class folders in {args.data}, found {len(class_dirs)}")

    leaf_map = load_leaf_map(args.leaf_map)
    rng = random.Random(SEED)
    rows, found_by = [], Counter()

    for class_dir in class_dirs:
        groups = defaultdict(list)
        unknown_leaf = []
        for file in sorted(class_dir.iterdir(), key=lambda f: f.name):
            if file.suffix.lower() in IMAGE_TYPES:
                group, source = leaf_group(class_dir.name, file.name, leaf_map)
                groups[group].append(file.name)
                found_by[source] += 1
                if source == "frame number":
                    unknown_leaf.append(file.name)

        sets = split_class(groups, rng)
        file_sets = {name: sets[group]
                     for group, names in groups.items() for name in names}
        unused = find_unused(unknown_leaf, file_sets)

        for group in sorted(groups):
            for name in groups[group]:
                final_set = "unused" if name in unused else file_sets[name]
                rows.append((class_dir.name, name, group, final_set))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "split.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["class", "file", "group", "set"])
        writer.writerows(rows)

    columns = [*RATIOS, "unused"]
    counts = Counter((row[0], row[3]) for row in rows)
    with open(args.out / "class_counts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["class", *columns, "total"])
        for class_dir in class_dirs:
            numbers = [counts[class_dir.name, s] for s in columns]
            writer.writerow([class_dir.name, *numbers, sum(numbers)])

    print(f"{len(rows)} photos, {len(class_dirs)} classes")
    for s in columns:
        n = sum(row[3] == s for row in rows)
        print(f"  {s:6} {n:6}  {n / len(rows):.1%}")
    print("How the leaf was identified:")
    for source, n in found_by.most_common():
        print(f"  {source:12} {n:6}  {n / len(rows):.1%}")
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
