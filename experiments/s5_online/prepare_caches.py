"""Idempotently build the MFCC caches of the four-arm study.

    python -m experiments.s5_online.prepare_caches --data_root DIR --out_root DIR

Writes ``<out_root>/sc10_mfcc_published`` (the split the official code
executes; reproduction) and ``<out_root>/sc10_mfcc_speaker_disjoint`` (official
validation/testing lists; the controlled evaluation). An existing cache is
accepted only if its digests verify AND its manifest records the expected
scheme; anything else is refused rather than overwritten. Test arrays are
written (prepare needs every split for the manifest) but their contents are
never inspected here.
"""
from __future__ import annotations

import argparse
import json
import os

from dataloaders import speech_commands10 as SC

CACHES = {"published": "sc10_mfcc_published", "speaker_disjoint": "sc10_mfcc_speaker_disjoint"}


def ensure(data_root, out_root, scheme):
    cache = os.path.join(out_root, CACHES[scheme])
    if os.path.exists(os.path.join(cache, "manifest.json")):
        _, m = SC.load_splits(cache, ("train", "val"))       # verifies digests
        if m.get("split_scheme") != scheme:
            raise SystemExit(f"REFUSING: {cache} records split "
                             f"{m.get('split_scheme')!r}, expected {scheme!r}")
        return cache, m, "verified"
    if os.path.exists(cache) and os.listdir(cache):
        raise SystemExit(f"REFUSING: {cache} exists without a manifest")
    m = SC.prepare(data_root, cache, scheme=scheme)
    return cache, m, "prepared"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--schemes", default="published,speaker_disjoint")
    a = ap.parse_args(argv)
    report = {}
    for scheme in a.schemes.split(","):
        cache, m, how = ensure(a.data_root, a.out_root, scheme)
        report[scheme] = dict(cache=cache, status=how, counts=m["counts"],
                              speaker_overlap=m.get("speaker_overlap"),
                              file_list_sha256=m["file_list_sha256"])
        if scheme == "speaker_disjoint" and any(m["speaker_overlap"].values()):
            raise SystemExit(f"REFUSING: speaker overlap in {cache}: {m['speaker_overlap']}")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
