"""Read-only analysis helpers: rebuild each arm from its config, restore checkpoints.
Never opens the test split (SC.load_splits with train/val only)."""
import argparse, json, os, sys
import jax, jax.numpy as jnp, numpy as onp
REPO = os.environ["REPO"]; sys.path.insert(0, REPO)
jax.config.update("jax_default_matmul_precision", "highest")
from experiments.gp import rawat_benchmark as RB
from dataloaders import speech_commands10 as SC
from s5.checkpointing import restore_checkpoint
RES = os.path.expanduser(os.environ.get("G0_RESULTS", "~/transport-study-results/train-g0-priority-seed0"))
CACHE = os.path.expanduser(os.environ.get("SC_CACHE", "~/Documents/rqf-data/s5-online-caches/sc10_mfcc_speaker_disjoint"))
ARMS = ["transport-online-U20-disc", "tss-rtrl-P177", "alpha_p_s5-spatial-L2", "alpha_p_s5-full-L2"]

def args_of(arm):
    c = json.load(open(os.path.join(RES, arm, "config.json")))["config"]
    return argparse.Namespace(**c)

def states(arm):
    a = args_of(arm)
    model, eval_model, s0, _ = RB.init_everything(a, 961)
    best, _, mb = restore_checkpoint(os.path.join(RES, arm), "best", s0, s0.batch_stats)
    last, _, ml = restore_checkpoint(os.path.join(RES, arm), "last", s0, s0.batch_stats)
    return a, model, eval_model, s0, best, last, mb, ml

_DATA = None
def data():
    global _DATA
    if _DATA is None:
        _DATA, _ = SC.load_splits(CACHE, ("train", "val"))
    return _DATA

def metrics(arm):
    return [json.loads(l) for l in open(os.path.join(RES, arm, "metrics.jsonl")) if l.strip()]
