"""Idempotently build and verify the raw-waveform cache of the alpha-P-S5 pilot.

    python -m experiments.raw_audio.prepare_cache --data_root DIR --out_root DIR \
        [--mfcc_cache DIR]

Writes ``<out_root>/sc10_raw_speaker_disjoint`` (train and val only; the test
audio is never decoded). An existing cache is accepted only if its train/val
digests verify and its manifest records the speaker-disjoint split and the raw
input; anything else is refused, never overwritten. With --mfcc_cache, the raw
cache's split file-list digests (train, val AND test) must equal the MFCC
cache's, so both benchmarks use exactly the same files.
"""
from __future__ import annotations

import argparse
import json
import os

from dataloaders import speech_commands10 as SC
from dataloaders import speech_commands_raw as RAW

NAME = "sc10_raw_speaker_disjoint"


def ensure(data_root, out_root, verify_only=False):
    cache = os.path.join(out_root, NAME)
    if verify_only and not os.path.exists(os.path.join(cache, "manifest.json")):
        raise SystemExit(f"REFUSING: no raw cache at {cache} (build it with slurm/raw_cache.sbatch)")
    if os.path.exists(os.path.join(cache, "manifest.json")):
        _, m = SC.load_splits(cache, ("train", "val"))           # verifies digests
        status = "verified"
    elif os.path.exists(cache) and os.listdir(cache):
        raise SystemExit(f"REFUSING: {cache} exists without a manifest")
    else:
        m = RAW.prepare(data_root, cache, scheme="speaker_disjoint")
        status = "prepared"
    if m.get("split_scheme") != "speaker_disjoint" or RAW.input_spec(m) != (RAW.SEQ_LEN, 1, "raw"):
        raise SystemExit(f"REFUSING: {cache} is not the speaker-disjoint raw cache")
    if any(m["speaker_overlap"].values()):
        raise SystemExit(f"REFUSING: speaker overlap in {cache}: {m['speaker_overlap']}")
    if os.path.exists(os.path.join(cache, "test_x.npy")):
        raise SystemExit(f"REFUSING: {cache} contains a test array")
    return cache, m, status


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--mfcc_cache", default=None)
    ap.add_argument("--verify_only", action="store_true", help="never build; verify an existing cache")
    a = ap.parse_args(argv)
    cache, m, status = ensure(a.data_root, a.out_root, a.verify_only)
    rep = dict(cache=cache, status=status, counts=m["counts"], input=m["input"],
               standardization=m["standardization"], file_list_sha256=m["file_list_sha256"])
    if a.mfcc_cache:
        with open(os.path.join(a.mfcc_cache, "manifest.json")) as fh:
            mm = json.load(fh)
        same = {k: mm["file_list_sha256"][k] == m["file_list_sha256"][k]
                for k in ("train", "val", "test")}
        rep["same_files_as_mfcc_cache"] = same
        if not all(same.values()) or mm["counts"] != m["counts"]:
            raise SystemExit(f"REFUSING: raw and MFCC caches use different files: {same}")
    print(json.dumps(rep, indent=2))
    print("RAW_CACHE=PASS")
    return rep


if __name__ == "__main__":
    main()
