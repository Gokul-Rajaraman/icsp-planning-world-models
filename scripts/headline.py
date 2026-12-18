"""Headline tables for the README: per-setting averages across tasks and offsets, and per-offset tables on the
standard test, with the deployable ICSP variant (estimated k) tested against the best other method.

    python scripts/headline.py        -> results/HEADLINE.md
"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import hboot, k_info

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("cube", "pusht", "reacher", "tworoom")
EST = "icsp,k=est,horizon=nominal"
# column -> name per setting kind ("ud" = unknown deadline, budget fixed at 200)
COLS = [("ICSP est. k", {"*": EST}),
        ("ICSP k-free", {"*": "icsp,k=none,horizon=max", "ud": "icsp,k=none"}),
        ("ICSP oracle k", {"*": "icsp", "ud": None}),
        ("SPiRL-style k-free", {"*": "spirl,horizon=max", "ud": "spirl"}),
        ("SAGE est. k", {"*": "sage,k=est"}),
        ("SAGE oracle k", {"*": "sage", "ud": None}),
        ("LeFlow (authors')", {"*": "leflow_rel"}),
        ("LeFlow (ours)", {"*": "leflow"}),
        ("SkiMo", {"*": "skimo,cost=min"}),
        ("LeWM", {"*": "lewm"})]
NOT_BASELINES = ("icsp", "prior_mean", "prior_bon", "leplanner", "tune:")


def kind(setting):
    test, off, b = setting.split("_")
    return "ud" if test == "standard" and int(b[1:]) == 200 and int(off[3:]) in (25, 50) else test


def load():
    D, K = defaultdict(dict), {}
    for t in TASKS:
        for f in glob.glob(str(ROOT / "results" / t / "*" / "*" / "ts*_es*.json")):
            p = Path(f); s, n = p.parent.parent.name, p.parent.name
            if n.startswith(("tune:",)) or n.endswith(",repro"):
                continue
            r = json.load(open(f))
            D[(t, s, n)][(r["train_seed"], r["eval_seed"])] = np.asarray(r["episode_successes"], float)
            K[(t, s, n)] = k_info(r)
    return D, K


def mean(runs):
    return 100 * np.mean([v.mean() for v in runs.values()])


def name_for(col, setting, K, t):
    m = col[1]; n = m.get(kind(setting), m["*"])
    if n == "spirl" and K.get((t, setting, n), "-") != "-":         # default horizon uses k on TwoRoom/Reacher
        return None
    return n


def averages(D, K):
    kinds = [("standard", "Standard"), ("cross", "Cross-episode"), ("stitch", "Stitching"), ("perturb", "Perturbation"),
             ("ud", "Unknown deadline")]
    settings = sorted({(t, s) for t, s, _ in D})
    out = ["## Average success per setting, across tasks and offsets", "",
           "Mean over the (task, offset) cells where every listed method ran; '-' = not applicable (the method needs k, "
           "which the unknown-deadline test hides). Seeds 47-51, 3 train seeds, budget 2 x offset (200 in the unknown-"
           "deadline test).", "",
           "| setting (cells) | " + " | ".join(c[0] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
    allv = defaultdict(list)
    for kd, label in kinds:
        cells = [(t, s) for t, s in settings if kind(s) == kd]
        cols = [c for c in COLS if c[1].get(kd, c[1]["*"]) is not None]
        req = [c for c in cols if not (kd == "ud" and c[0].startswith("SPiRL"))]   # SPiRL: own cells in this row
        ok = []
        for t, s in cells:
            names = [name_for(c, s, K, t) for c in req]
            if all(n is not None and (t, s, n) in D for n in names):
                ok.append((t, s))
        row = []
        for c in COLS:
            if c not in cols:
                row.append("-"); continue
            cc = [(t, s) for t, s in ok if name_for(c, s, K, t) is not None and (t, s, name_for(c, s, K, t)) in D]
            v = [mean(D[(t, s, name_for(c, s, K, t))]) for t, s in cc]
            row.append(f"{np.mean(v):.1f}" + ("*" if len(cc) < len(ok) else "")); allv[c[0]] += v
        out.append(f"| {label} ({len(ok)}) | " + " | ".join(row) + " |")
    out.append("| All cells | " + " | ".join(f"{np.mean(allv[c[0]]):.1f}" for c in COLS) + " |")
    note = ["", "In the unknown-deadline row, ICSP k-free uses the budget horizon (200 steps, which no longer reveals k) "
            "and * marks SPiRL-style, which counts only Cube and PushT there: on TwoRoom and Reacher its default horizon uses "
            "k.", ""]
    return out + note


def per_offset(D, K):
    out = ["## Standard test, per offset (seeds 47-51, 3 train seeds, budget 2 x offset)", "",
           "Δ = ICSP est. k minus the best other method in that cell that, like it, uses neither the true k nor the "
           "episode budget (any such baseline in the benchmark, chosen on these eval seeds, which favours the baseline); 95% CI from the hierarchical paired bootstrap; * = CI excludes 0.", ""]
    show = [COLS[0], COLS[1], COLS[3], COLS[4], COLS[6], COLS[8], COLS[9]]
    for off in (25, 50, 100, 150, 200):
        s = f"standard_off{off}_b{2 * off}"
        rows = [t for t in TASKS if (t, s, EST) in D]
        if not rows:
            continue
        out += [f"**Goal offset {off}**", "", "| task | " + " | ".join(c[0] for c in show) +
                " | best other method | Δ ICSP est. k vs best other |", "|---|" + "---|" * (len(show) + 2)]
        for t in rows:
            cells = []
            for c in show:
                n = name_for(c, s, K, t)
                cells.append(f"{mean(D[(t, s, n)]):.1f}" if n and (t, s, n) in D else "-")
            others = {n: mean(D[(tt, ss, n)]) for tt, ss, n in D if (tt, ss) == (t, s) and not n.startswith(NOT_BASELINES)
                      and K[(tt, ss, n)] in ("-", "est")}
            b = max(others, key=others.get)
            d = hboot(D[(t, s, EST)], D[(t, s, b)])
            star = "*" if d[1] > 0 or d[2] < 0 else ""
            cells += [f"{others[b]:.1f} ({b})", f"{d[0]:+.1f}{star} [{d[1]:+.1f}, {d[2]:+.1f}]"]
            out.append(f"| {t} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def offset100(D, K):
    s = "standard_off100_b200"
    out = ["## One setting, all four tasks: standard test, goal 100 steps ahead, budget 200", "",
           "| method | knows about time to goal | " + " | ".join(TASKS) + " | mean |", "|---|---|" + "---|" * (len(TASKS) + 1)]
    for c in COLS:
        v = [mean(D[(t, s, name_for(c, s, K, t))]) for t in TASKS]
        kk = "/".join(sorted({K[(t, s, name_for(c, s, K, t))] for t in TASKS}))
        out.append(f"| {c[0]} | {kk} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {np.mean(v):.1f} |")
    return out + [""]


def main():
    D, K = load()
    lines = ["# Headline results", ""] + offset100(D, K) + averages(D, K) + per_offset(D, K)
    open(ROOT / "results" / "HEADLINE.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
