"""Flickr8k: 8,091 photos, five captions each, written by people, with the official train / dev / test split.

Files expected under data/flickr8k/ (downloaded by `download()`):
    Flicker8k_Dataset/*.jpg, Flickr8k.token.txt, Flickr_8k.{trainImages,devImages,testImages}.txt
"""

from __future__ import annotations

import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from mlscratch.utils.common import ROOT

DATA = ROOT / "data" / "flickr8k"
URL = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k"


def download(root: Path = DATA) -> Path:
    """Download and unzip Flickr8k (1 GB of images, 2 MB of text) if it is not there yet."""
    root.mkdir(parents=True, exist_ok=True)
    for name, check in (("Flickr8k_text", "Flickr8k.token.txt"), ("Flickr8k_Dataset", "Flicker8k_Dataset")):
        if (root / check).exists():
            continue
        archive = root / f"{name}.zip"
        if not archive.exists():
            print(f"downloading {name}.zip ...")
            urllib.request.urlretrieve(f"{URL}/{name}.zip", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(root)
    return root


def normalize(caption: str) -> str:
    """Lower case, letters only, single spaces: 'A dog runs.' -> 'a dog runs'."""
    return " ".join(re.sub(r"[^a-z ]", " ", caption.lower()).split())


def load_captions(root: Path = DATA) -> dict[str, list[str]]:
    """image file name -> its normalized captions (five per image)."""
    caps: dict[str, list[str]] = defaultdict(list)
    for line in (root / "Flickr8k.token.txt").read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        key, text = line.split("\t", 1)
        image = key.split("#")[0]
        if (root / "Flicker8k_Dataset" / image).exists():  # a few captions name images that are not in the archive
            caps[image].append(normalize(text))
    return dict(caps)


def load_split(name: str, root: Path = DATA) -> list[str]:
    """Image names of the official split: 'train' (6,000), 'dev' (1,000) or 'test' (1,000)."""
    lines = (root / f"Flickr_8k.{name}Images.txt").read_text().split()
    return [x for x in lines if (root / "Flicker8k_Dataset" / x).exists()]
