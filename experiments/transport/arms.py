"""Arm specifications of the controlled Speech Commands campaign -> runner flags.

Grammar (one token per run; the controlled protocol is implied: speaker-disjoint
split, causal LayerNorm, per_step objective):

    native_s5:full[@L<n>]  native_s5:spatial[@L<n>]  alpha_p_s5:full[@L<n>]  alpha_p_s5:spatial[@L<n>]
    native_s5:structured                       one layer, fixed input projection
    transport:<full|online|current>:<lines>[:disc|:unit_circle][:beta=<b>[,<b>...]]
        (default disc). beta: FIXED per-line clock multipliers, c = beta c_original
        (fractions like 1/4; one value for all lines, or a list cycled over the
        lines, line u -> entry u mod len). Name suffix -b1_4, -b1-1_2-1_4-1_8.
    tss:<rtrl|spatial>:<cells>
    raw:<native_s5|alpha_p_s5>:<full|spatial>:<per_step|pooled>[@L<n>][:streaming]
        RAW-WAVEFORM pilot (16000 x 1 samples, cache sc10_raw_speaker_disjoint,
        --expect_input raw). The objective is explicit: per_step (mean over steps
        of the per-step cross entropy) or pooled (Rawat's full-BPTT objective:
        cross entropy of head(mean_t features), `--objective pooled_features`),
        for BOTH rules. Gradient implementation: reverse mode (parallel scan;
        accelerated) unless :streaming (spatial per_step only: the genuinely
        streaming engine, profiled for its costs). Name raw-<family>-<rule>-L<n>-<obj>[-streaming].
    raw:transport:<full|online|current|conventional|conventional_online>:<lines>:<per_step|pooled>:fe[:beta=<b>][:unroll=<k>][:lcg][:streaming]
        conventional = the matched two-payload comparator (no polarisation;
        theta steers the clock only), trained with full BPTT;
        conventional_online = the same comparator trained with its exact
        forward steering tangent (no reverse pass in time; equal gradients);
        streaming: pooled only, like online/current.
        transport on the raw waveform behind the fixed acoustic front end (fe is
        required: docs/RAW_AUDIO_CAMPAIGN.md). beta defaults to 1/200 (the
        MFCC-selected 1/2 at 160 frames/s in physical time). Disc map.
        unroll=k: EXECUTION option of the reverse-mode path (--scan_unroll k:
        lax.scan unrolling; same model and gradients, float32 rounding of the
        front end differs ~1e-6); not with :streaming.
        lcg: formation log_clock_gain (--formation log_clock_gain; polarized
        lines, reverse mode): the per-line parameter is a log clock gain delta on
        the frozen initial angle (s5/transport/line.py). Name suffix -lcg.
        Name raw-transport-<rule>-U<lines>-<obj>-fe-b<beta>[-u<k>][-lcg][-streaming].
    :fe on raw:tss / raw:<s5> arms: the same fixed front end before the learner
        (--frontend envelope20; name suffix -fe). Streaming with fe: pooled only.
    raw:tss:<rtrl|spatial>:<cells>:<per_step|pooled>[:fe][:streaming]
        TSS on the raw waveform (n_in = 1; 218 cells = the parameter-matched
        48,922). Reverse mode (accelerated; rtrl = exact, spatial = the
        one-frame truncation) unless :streaming: the genuinely online engine
        (per_step: rtrl only, s5.structured.rtrl; pooled: rtrl and spatial,
        s5.pooled_online). With :fe the poles keep their MFCC physical time
        scales (--tss_time_scale 100 = samples per MFCC frame; without fe: 1,
        the unadapted raw-c1 baseline). Name
        raw-tss-<rule>-P<cells>-<obj>[-fe-ts100][-streaming].

S5 shapes: width/state 64 (paper Table 2); depth from @L<n>, else --n_layers.

Gradient implementation (`--grad_impl`): the rules with a validated streaming
engine TRAIN with it - transport online, tss rtrl, native/alpha-P S5 spatial
(s5/streaming_training.py; no time-indexed tape). Every other rule (BPTT
`full`, transport `current`, tss `spatial`, `structured`) trains in reverse
mode, unchanged.

    python -m experiments.transport.arms flags SPEC [--n_layers 2]   one flag per line
    python -m experiments.transport.arms name  SPEC [--n_layers 2]
    python -m experiments.transport.arms input SPEC                  raw | mfcc (which cache)
    python -m experiments.transport.arms check SPEC...               exit 1 on a bad spec
"""
import argparse
import re
import sys

S5 = ("native_s5", "alpha_p_s5")
COMMON = ["--objective", "per_step", "--norm", "layer", "--final_norm", "layer",
          "--expect_split_scheme", "speaker_disjoint"]


STREAMING = ["--grad_impl", "streaming"]


RAW_COMMON = ["--norm", "layer", "--final_norm", "layer",
              "--expect_split_scheme", "speaker_disjoint", "--expect_input", "raw"]
RAW_OBJECTIVE = {"per_step": "per_step", "pooled": "pooled_features"}
FRONTEND = ["--frontend", "envelope20"]
#: raw transport clock: the g5-selected beta = 1/2 at 160 MFCC frames/s, in
#: physical time at 16 kHz (impulse horizons verified: docs/RAW_AUDIO_CAMPAIGN.md)
RAW_TRANSPORT_BETA = "1/200"
#: TSS behind the front end ticks once per raw sample: 16000 / 160 = 100 samples
#: per MFCC frame (the MFCC hop), so the poles keep their MFCC physical time
#: scales (s5/tss/model.py `time_scale`). TSS on the bare sample (raw-c1, no fe)
#: is the retained unadapted baseline and keeps 1.
RAW_TSS_TIME_SCALE = "100"


def parse(spec, n_layers=2, width=64):
    m = re.fullmatch(r"raw:(native_s5|alpha_p_s5):(full|spatial):(per_step|pooled)"
                     r"(?:@L([1-9]\d*))?(:fe)?(:streaming)?", spec)
    if m:
        fam, rule, obj, L, fe, streaming = (m.group(1), m.group(2), m.group(3),
                                            int(m.group(4) or n_layers), m.group(5), m.group(6))
        if streaming and (rule != "spatial" or obj != "per_step" or fe):
            raise ValueError(f"{spec!r}: the streaming engine implements spatial per_step "
                             "without the front end only")
        return dict(name=f"raw-{fam}-{rule}-L{L}-{obj}" + ("-fe" if fe else "")
                    + ("-streaming" if streaming else ""),
                    input="raw",
                    flags=["--arm", fam, "--learning", rule, "--d_model", str(width),
                           "--ssm_size", str(width), "--n_layers", str(L),
                           "--objective", RAW_OBJECTIVE[obj]] + RAW_COMMON
                    + (FRONTEND if fe else []) + (STREAMING if streaming else []))
    m = re.fullmatch(r"raw:transport:(full|online|current|conventional|conventional_online)"
                     r":([1-9]\d*):(per_step|pooled):fe"
                     r"(?::beta=([0-9/.]+(?:,[0-9/.]+)*))?(?::unroll=([1-9]\d*))?(:lcg)?(:streaming)?",
                     spec)
    if m:
        rule, lines, obj, beta, unroll, lcg, streaming = m.groups()
        if lcg and (streaming or rule.startswith("conventional")):
            raise ValueError(f"{spec!r}: the log-clock-gain formation is prepared for the "
                             "polarized lines in reverse mode (no stream)")
        if unroll and streaming:
            raise ValueError(f"{spec!r}: unroll is an execution option of the reverse-mode "
                             "(accelerated) path; the stream has its own sweep")
        beta = beta or RAW_TRANSPORT_BETA
        from s5.transport.line import parse_clock_scale
        parse_clock_scale(beta, int(lines))                      # ValueError on a bad spec
        if streaming and (rule in ("full", "conventional") or obj != "pooled"):
            raise ValueError(f"{spec!r}: streaming transport with the front end is "
                             "online/current/conventional_online, pooled")
        if rule == "conventional_online" and obj != "pooled":
            raise ValueError(f"{spec!r}: the conventional tangent rule is prepared for "
                             "the pooled objective")
        conv = rule.startswith("conventional")
        return dict(name=f"raw-transport-{rule}-U{lines}-{obj}-fe-b"
                    + "-".join(v.replace("/", "_") for v in beta.split(","))
                    + (f"-u{unroll}" if unroll else "") + ("-lcg" if lcg else "")
                    + ("-streaming" if streaming else ""),
                    input="raw",
                    flags=["--arm", "transport",
                           "--learning", {"conventional": "full",
                                          "conventional_online": "online"}.get(rule, rule),
                           "--lines", lines, "--input_map", "disc", "--clock_scale", beta]
                    + (["--representation", "conventional"] if conv else [])
                    + ["--objective", RAW_OBJECTIVE[obj]] + RAW_COMMON + FRONTEND
                    + (["--scan_unroll", unroll] if unroll else [])
                    + (["--formation", "log_clock_gain"] if lcg else [])
                    + (STREAMING if streaming else []))
    m = re.fullmatch(r"raw:tss:(rtrl|spatial):([1-9]\d*):(per_step|pooled)(:fe)?(:streaming)?", spec)
    if m:
        rule, cells, obj, fe, streaming = m.groups()
        if streaming and obj == "per_step" and (rule != "rtrl" or fe):
            raise ValueError(f"{spec!r}: per_step streaming TSS is rtrl without the front end only")
        return dict(name=f"raw-tss-{rule}-P{cells}-{obj}"
                    + (f"-fe-ts{RAW_TSS_TIME_SCALE}" if fe else "")
                    + ("-streaming" if streaming else ""),
                    input="raw",
                    flags=["--arm", "tss", "--learning", rule, "--cells", cells,
                           "--objective", RAW_OBJECTIVE[obj]] + RAW_COMMON
                    + (FRONTEND + ["--tss_time_scale", RAW_TSS_TIME_SCALE] if fe else [])
                    + (STREAMING if streaming else []))
    m = re.fullmatch(r"(native_s5|alpha_p_s5):(full|spatial)(?:@L([1-9]\d*))?", spec)
    if m:
        L = int(m.group(3) or n_layers)
        return dict(name=f"{m.group(1)}-{m.group(2)}-L{L}",
                    flags=["--arm", m.group(1), "--learning", m.group(2), "--d_model", str(width),
                           "--ssm_size", str(width), "--n_layers", str(L)] + COMMON
                    + (STREAMING if m.group(2) == "spatial" else []))
    if spec == "native_s5:structured":
        return dict(name="native_s5-structured-L1",
                    flags=["--arm", "native_s5", "--learning", "structured", "--d_model", str(width),
                           "--ssm_size", str(width), "--n_layers", "1"] + COMMON)
    m = re.fullmatch(r"transport:(full|online|current):([1-9]\d*)(?::(disc|unit_circle))?"
                     r"(?::beta=([0-9/.]+(?:,[0-9/.]+)*))?", spec)
    if m:
        imap = m.group(3) or "disc"
        name = f"transport-{m.group(1)}-U{m.group(2)}-{imap}"
        flags = ["--arm", "transport", "--learning", m.group(1), "--lines", m.group(2),
                 "--input_map", imap]
        if m.group(4):
            from s5.transport.line import parse_clock_scale
            parse_clock_scale(m.group(4), int(m.group(2)))      # ValueError on a bad spec
            name += "-b" + "-".join(v.replace("/", "_") for v in m.group(4).split(","))
            flags += ["--clock_scale", m.group(4)]
        return dict(name=name, flags=flags + COMMON
                    + (STREAMING if m.group(1) == "online" else []))
    m = re.fullmatch(r"tss:(rtrl|spatial):([1-9]\d*)", spec)
    if m:
        return dict(name=f"tss-{m.group(1)}-P{m.group(2)}",
                    flags=["--arm", "tss", "--learning", m.group(1), "--cells", m.group(2)] + COMMON
                    + (STREAMING if m.group(1) == "rtrl" else []))
    raise ValueError(f"bad arm spec {spec!r}; see experiments/transport/arms.py")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["flags", "name", "check", "input"])
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--n_layers", type=int, default=2)
    a = ap.parse_args(argv)
    try:
        parsed = [parse(s, a.n_layers) for s in a.specs]
    except ValueError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    if a.cmd == "flags":
        print("\n".join(parsed[0]["flags"]))
    elif a.cmd == "name":
        print(parsed[0]["name"])
    elif a.cmd == "input":
        print(parsed[0].get("input", "mfcc"))
    names = [p["name"] for p in parsed]
    if len(set(names)) != len(names):
        print(f"FAIL: duplicate arms {names}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
