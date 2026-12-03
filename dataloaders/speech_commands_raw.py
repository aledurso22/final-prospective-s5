"""Speech Commands v0.02, 10-word subset, RAW WAVEFORM (Rawat et al. raw input).

One second at 16 kHz, one scalar sample per step: x has shape (N, 16000, 1).
The front end follows the official `speech_commands_raw` data configuration
(prospective-rqf d4bc09a, configs/data/speech_commands_raw.yaml: sequence_length
16000, feature_dim 1, normalize with training-split statistics) and this
repository's MFCC cache wherever the two must agree:

* decoding: `speech_commands10._decode_wav` (16-bit PCM, int16 / 32768);
* length: short clips are zero-padded at the end and long clips truncated to
  16000 samples, exactly as `speech_commands10._load_wav` does before its MFCC;
* split: `speech_commands10.build_splits` (same file lists, same digests);
* standardization: "feature-wise from the training split", i.e. ONE mean and
  ONE standard deviation (feature_dim 1) over every sample of every padded
  training clip, accumulated in float64.

The TEST SPLIT IS NEVER DECODED. Its file list is enumerated (names only) so the
manifest can record the same split digests as the MFCC cache, but no test audio
is read and no test array is written. `speech_commands10.load_splits(cache,
("train", "val"))` reads this cache; `speech_commands10.load` (which opens test)
refuses it, because the manifest has no test feature digest.
"""
from __future__ import annotations

import json
import os

import numpy as onp

from dataloaders import speech_commands10 as SC

SEQ_LEN = SC.SAMPLE_RATE          #: 16000 samples (one second)
N_IN = 1
INPUT = dict(kind="raw_waveform", sample_rate=SC.SAMPLE_RATE, seq_len=SEQ_LEN,
             n_in=N_IN, padding="zeros at the end to 16000 samples, then truncate",
             decode="16-bit PCM, int16/32768 (speech_commands10._decode_wav)",
             normalization="one mean and one std over all training samples")
BUILT_SPLITS = ("train", "val")


def clip(path):
    """(16000,) float32 waveform of one file, padded/truncated like the MFCC cache."""
    y = SC._decode_wav(path)
    if y.shape[0] < SEQ_LEN:
        y = onp.pad(y, (0, SEQ_LEN - y.shape[0]))
    return onp.ascontiguousarray(y[:SEQ_LEN], dtype=onp.float32)


def prepare(root, cache_dir, scheme="speaker_disjoint", limit=None):
    """Decode TRAIN and VAL once, standardize with training statistics, write
    (N, 16000, 1) float32 arrays plus an auditable manifest. Test is not decoded."""
    os.makedirs(cache_dir, exist_ok=True)
    splits = SC.build_splits(root, scheme=scheme)
    manifest = dict(words=list(SC.WORDS), split_seed=SC.SPLIT_SEED, split_scheme=scheme,
                    speaker_overlap=SC.speaker_overlap(splits),
                    fractions=list(SC.SPLIT_FRACTIONS), input=INPUT,
                    built_splits=list(BUILT_SPLITS),
                    test_note="test file list enumerated for its digest only; "
                              "no test audio decoded, no test array written",
                    counts={}, file_list_sha256={}, feature_sha256={})
    for name, items in splits.items():
        if limit:
            items = items[:limit]
            splits[name] = items
        manifest["counts"][name] = len(items)
        manifest["file_list_sha256"][name] = SC._sha256_bytes(
            "\n".join(f"{p}\t{y}" for p, y in items).encode())

    # pass 1: training statistics (float64 accumulation over every sample)
    s = ss = 0.0
    n = 0
    for rel, _ in splits["train"]:
        w = clip(os.path.join(root, rel)).astype(onp.float64)
        s += w.sum(); ss += (w * w).sum(); n += w.size
    mu = s / n
    sd = float(onp.sqrt(max(ss / n - mu * mu, 0.0)))
    sd = 1.0 if sd < 1e-8 else sd
    manifest["standardization"] = dict(mean=[mu], std=[sd], n_samples=n)

    # pass 2: standardized arrays written through a memory map (no 2 GB copy)
    for name in BUILT_SPLITS:
        items = splits[name]
        fp = os.path.join(cache_dir, f"{name}_x.npy")
        lp = os.path.join(cache_dir, f"{name}_y.npy")
        X = onp.lib.format.open_memmap(fp, mode="w+", dtype=onp.float32,
                                       shape=(len(items), SEQ_LEN, N_IN))
        Y = onp.zeros((len(items),), onp.int32)
        for i, (rel, y) in enumerate(items):
            X[i, :, 0] = ((clip(os.path.join(root, rel)) - mu) / sd).astype(onp.float32)
            Y[i] = y
        X.flush(); del X
        onp.save(lp, Y)
        manifest["feature_sha256"][name] = dict(x=SC._sha256_file(fp), y=SC._sha256_file(lp))
    with open(os.path.join(cache_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def input_spec(manifest):
    """(seq_len, n_in, kind) recorded by a cache manifest (MFCC caches predate
    the `input` field and are (161, 20, 'mfcc'))."""
    inp = manifest.get("input")
    if inp is None:
        return SC.N_FRAMES, SC.N_MFCC, "mfcc"
    return int(inp["seq_len"]), int(inp["n_in"]), "raw" if inp["kind"] == "raw_waveform" else inp["kind"]
