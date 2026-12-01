"""Verify that a Speech Commands tree yields exactly the validated splits.

    python -m experiments.transport.check_dataset --data_root /Local/datasets/GSC
    python -m experiments.transport.check_dataset --cache_root DIR   (after prepare_caches)

Reads only file names and the official list files; writes nothing. The
expected digests are those of the caches validated on 2026-11-27 from
speech_commands_v0.02.tar.gz (sha256 af14739e...). With --cache_root, compares
the built caches' split digests (must match) and feature digests (reported:
MFCC values may differ in the last bits across torch/torchaudio versions).
"""
import argparse
import hashlib
import json
import os
import sys

from dataloaders import speech_commands10 as SC

EXPECTED_FILES = {
    "speaker_disjoint": {
        "train": "ffec070ba44fc66ae5b0f5b84398207423d27af39e999d5bc4d1b489ded7a1d8",
        "val": "dd6d642ed50d9eb0d8f2e1be17867c438eefa2fcb2abc6eeb592a9c1be817d45",
        "test": "43cf7f154a707ef074a9bc8b949603b1966764f11d26d184c96d020509157a86"},
    "published": {
        "train": "2018ce67a2b810213e5d976d8900e7e6022b9905e688f8e90cd95d27e8c20450",
        "val": "c7aed142aca6d9a9ed71c11a33cc9dbd2385383804a6e7a29774012c3802aa67",
        "test": "93c526766a998129dacf0261d2315de1dc7001d94aa3b575357c34ce316ff894"},
}
EXPECTED_COUNTS = {"speaker_disjoint": {"train": 30769, "val": 3703, "test": 4074},
                   "published": {"train": 26977, "val": 5777, "test": 5792}}
EXPECTED_FEATURES = {   # laptop caches, torch 2.13.0 / torchaudio 2.11.0
    "speaker_disjoint": {"train": "7c2b14d688f1ac6ab709b84e80ee2764c29320e0001ebea3111152185f8f889c",
                         "val": "e175322a0f2ec1369b75c86b04aef957344d8d37abc2d5b63272b053ddf12a16"},
    "published": {"train": "4432554a82c2a6d9e838fb661eb1c7e73732a4bff111ebebb295c4245a74723c",
                  "val": "15aa0ec42128be430c7c32e37918a2f78300a55c1a254b20962fde5d41094d50"},
}
CACHES = {"speaker_disjoint": "sc10_mfcc_speaker_disjoint", "published": "sc10_mfcc_published"}


def check_tree(root):
    out, ok = {}, True
    for scheme in ("speaker_disjoint", "published"):
        splits = SC.build_splits(root, scheme=scheme)
        for name, items in splits.items():
            d = hashlib.sha256("\n".join(f"{p}\t{y}" for p, y in items).encode()).hexdigest()
            good = (d == EXPECTED_FILES[scheme][name]
                    and len(items) == EXPECTED_COUNTS[scheme][name])
            ok &= good
            out[f"{scheme}/{name}"] = dict(count=len(items), match=good)
    return ok, out


def check_caches(cache_root):
    out, ok = {}, True
    for scheme, sub in CACHES.items():
        path = os.path.join(cache_root, sub, "manifest.json")
        if not os.path.exists(path):
            out[scheme] = "missing"
            ok &= scheme != "speaker_disjoint"
            continue
        m = json.load(open(path))
        files = all(m["file_list_sha256"][k] == v for k, v in EXPECTED_FILES[scheme].items())
        ok &= files and m.get("split_scheme") == scheme
        feats = {k: m["feature_sha256"][k]["x"] == v for k, v in EXPECTED_FEATURES[scheme].items()}
        out[scheme] = dict(split_files_match=files, counts=m["counts"],
                           torchaudio=m.get("torchaudio_version"),
                           features_bitwise_equal_to_laptop=feats,
                           speaker_overlap=m.get("speaker_overlap"))
    return ok, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root")
    ap.add_argument("--cache_root")
    a = ap.parse_args(argv)
    ok, rep = (check_tree(a.data_root) if a.data_root else check_caches(a.cache_root))
    print(json.dumps(dict(ok=ok, **rep), indent=1))
    if not ok:
        sys.exit("DATASET CHECK FAILED: not the validated Speech Commands v0.02 splits")


if __name__ == "__main__":
    main()
