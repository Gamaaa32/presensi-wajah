"""Download/extract the training photos for scripts/train_head.py and build the matching test set.

Everything is split by PERSON, so nobody is both trained on and tested on. Members' photos are never
used for training.

    data/train/{train,val}/<person>/*.jpg   IMSFD (from Mendeley) and LFW people with >= 2 photos
    data/eval_ft/                           data/eval/ minus every person that appears in data/train/

Usage: python scripts/prepare_train_data.py <path to lfw.tgz>
"""

import hashlib
import json
import random
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN, EVAL, EVAL_FT = ROOT / "data" / "train", ROOT / "data" / "eval", ROOT / "data" / "eval_ft"
API = "https://data.mendeley.com/public-api/datasets/f6f3y6ndgw"
SEED = 42
IMSFD_TEST_PEOPLE = 20
IMSFD_VAL_PEOPLE = 8
IMSFD_PER_PERSON = 30
LFW_PER_PERSON = 10
LFW_VAL_SHARE = 0.1


def imsfd_person(name: str) -> str:
    return re.search(r"\d{8,}", name)[0]  # te_X, tr_X and X are the same person


def split_people(people: list[str], n_val: int) -> tuple[list[str], list[str]]:
    """(train, val), disjoint and reproducible."""
    val = set(random.Random(SEED).sample(sorted(people), n_val))
    return sorted(set(people) - val), sorted(val)


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "python-client"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except OSError:  # the server sometimes resets the connection
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def fetch_imsfd(test_people: set[str], used: set[str]) -> None:
    folders = json.loads(_get(f"{API}/folders/1"))
    with ThreadPoolExecutor(4) as pool:
        listings = list(pool.map(lambda f: json.loads(_get(f"{API}/files?folder_id={f['id']}&version=1")), folders))
    photos: dict[str, list[dict]] = defaultdict(list)
    for item in (i for listing in listings for i in listing):
        if item["filename"].lower().endswith(".jpg"):
            photos[imsfd_person(item["filename"])].append(item)
    pool_people = [p for p in photos if p not in test_people]
    train, val = split_people(pool_people, IMSFD_VAL_PEOPLE)
    jobs = []
    for part, people in (("train", train), ("val", val)):
        for person in people:
            items = sorted(photos[person], key=lambda i: (i["filename"], i["id"]))
            for item in random.Random(SEED).sample(items, min(IMSFD_PER_PERSON, len(items))):
                folder = TRAIN / part / f"imsfd_{person}"
                jobs.append((item["content_details"]["download_url"], folder / f"{item['id'][:8]}.jpg"))

    def download(job):
        url, target = job
        if target.exists():
            return
        data = _get(url)
        if hashlib.sha256(data).hexdigest() not in used:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, jobs))
    print(f"IMSFD: {len(train)} orang train, {len(val)} val, {len(test_people)} disisihkan untuk uji")


def extract_lfw(archive: Path, used: set[str]) -> set[str]:
    pattern = re.compile(r"^lfw/([^/\\]+)/(\1_\d{4}\.jpg)$")
    with tarfile.open(archive, "r:gz") as tar:
        members: dict[str, list[str]] = defaultdict(list)
        for name in tar.getnames():
            if match := pattern.match(name):
                members[match[1]].append(name)
    people = [p for p, names in members.items() if len(names) >= 2]
    train, val = split_people(people, round(len(people) * LFW_VAL_SHARE))
    wanted = {}
    for part, group in (("train", train), ("val", val)):
        for person in group:
            names = sorted(members[person])
            for name in random.Random(SEED).sample(names, min(LFW_PER_PERSON, len(names))):
                wanted[name] = TRAIN / part / f"lfw_{person}" / Path(name).name
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name in wanted:
                data = tar.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() not in used:
                    wanted[member.name].parent.mkdir(parents=True, exist_ok=True)
                    wanted[member.name].write_bytes(data)
    print(f"LFW: {len(train)} orang train, {len(val)} val")
    return set(people)


def build_eval(test_people: set[str], lfw_trained: set[str]) -> None:
    if EVAL_FT.exists():
        shutil.rmtree(EVAL_FT)
    shutil.copytree(EVAL, EVAL_FT, ignore=shutil.ignore_patterns("sumber"))
    for photo in (EVAL_FT / "unknown" / "lfw").iterdir():
        if photo.stem.rsplit("_", 1)[0] in lfw_trained:
            photo.unlink()
    for photo in (EVAL_FT / "unknown" / "imsfd").iterdir():
        if imsfd_person(photo.name) not in test_people:
            photo.unlink()
    for source in sorted((EVAL_FT / "unknown").iterdir()):
        print(f"data uji {source.name}: {len(list(source.iterdir()))} foto")


def main(archive: str) -> None:
    in_test = sorted({imsfd_person(p.name) for p in (EVAL / "unknown" / "imsfd").iterdir()})
    test_people = set(random.Random(SEED).sample(in_test, IMSFD_TEST_PEOPLE))
    # a training photo that is byte-identical to a test or gallery photo would leak
    used = {hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in (EVAL, ROOT / "data" / "faces") for p in folder.rglob("*") if p.is_file()}
    lfw_trained = extract_lfw(Path(archive), used)
    fetch_imsfd(test_people, used - {hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (EVAL / "unknown" / "imsfd").iterdir()
                                     if imsfd_person(p.name) not in test_people})
    build_eval(test_people, lfw_trained)


if __name__ == "__main__":
    main(sys.argv[1])
