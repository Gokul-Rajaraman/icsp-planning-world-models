"""Collect every run into results.csv and write one markdown summary per task.

    python scripts/report.py [--ref icsp]

Differences against the reference use a hierarchical paired bootstrap: each draw resamples training seeds of each
method independently, then eval seeds (shared), then episodes within each eval seed (shared, so paired), and averages.
'*' marks a 95% interval that excludes 0. Group A = training-free planners, B = learned prior or policy + frozen
LeWM planning, C = model-free references (no planning), reported separately, D = SkiMo-style planning with a learned
skill-dynamics model (it breaks the rule that every planner uses the frozen LeWM; shown for reference only).
"""
import argparse, csv, glob, json, os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["task", "test", "offset", "budget", "setting", "group", "method", "name", "k_info", "train_seed", "eval_seed", "n",
          "success_rate", "blocks_per_replan", "wall_per_replan", "nn_plan", "nn_real", "n_iters", "horizon_mean",
          "time_s"]


# Published held-out table (README, seeds 47-51, one prior per task) that stage R reproduces.
PUBLISHED = {"icsp": dict(cube=(99.2, 97.6, 99.6), pusht=(92.0, 78.0, 71.6), tworoom=(99.6, 98.4, 98.4), reacher=(76.0, 78.8, 71.2)),
             "lewm": dict(cube=(67.6, 49.6, 63.2), pusht=(83.6, 43.2, 10.4), tworoom=(88.8, 52.8, 10.8), reacher=(62.0, 67.2, 66.8)),
             "gcbc_seeded": dict(cube=(85.6, 62.0, 78.8), pusht=(88.8, 50.0, 11.2), tworoom=(97.2, 76.0, 37.6), reacher=(62.0, 65.6, 71.2)),
             "gcbc_warm": dict(cube=(86.0, 67.2, 79.2), pusht=(86.8, 53.2, 22.8), tworoom=(98.8, 97.6, 83.2), reacher=(64.4, 72.8, 72.8)),
             "gcbc": dict(cube=(67.5, 57.3, 83.6), pusht=(51.2, 32.4, 20.8), tworoom=(100.0, 100.0, 100.0), reacher=(14.4, 10.8, 6.8))}
BEHAVIOURAL = {"cube", "pusht", "scene"}
A_PLANNERS = {"cem", "icem", "mppi", "cem_bank", "cem_manifold"}


def k_info(r):
    """What a run knows about the time to goal: 'k' (oracle steps-to-go), 'budget' (a horizon derived from the episode
    budget, which is 2k in the standard protocol), 'est' (regressed from the two latents), '-' (nothing)."""
    c = r.get("config", {}); m = r["method"]; hz = c.get("horizon"); k = c.get("k", "oracle")
    budget_leaks = c.get("budget") is None                   # explicit --budget = unknown-deadline test
    use = []
    if m in ("gcbc", "gcbc_warm", "gcbc_seeded"):
        use += ["k"] if c.get("use_k") else []
    elif m in A_PLANNERS:
        if (hz or "short") == "deadline" and budget_leaks:
            use.append("budget")
    elif m in ("icsp", "spirl", "vq", "prior_mean", "prior_bon"):
        if m in ("icsp", "prior_mean", "prior_bon") and k == "oracle":
            use.append("k" if c.get("k_scale", 1.0) == 1.0 else f"k*{c['k_scale']:g}")
        if k == "est":
            use.append("est")
        if m not in ("prior_mean", "prior_bon"):
            hz = hz or ("deadline" if r["task"] in BEHAVIOURAL else "nominal")
            if hz == "nominal" and k == "oracle" and "k" not in use:
                use.append("k")
            if (hz == "deadline" or (hz == "nominal" and k == "none")) and budget_leaks:
                use.append("budget")
    if m == "sage":                                          # remaining offset input + schedule from H, or estimated
        use.append("est" if k == "est" else "k")
    return "+".join(use) or "-"


def load(results):
    runs = []
    for f in glob.glob(os.path.join(results, "*", "*", "*", "ts*_es*.json")):
        r = json.load(open(f)); r["setting"] = Path(f).parent.parent.name; r["name"] = Path(f).parent.name
        if r["method"] == "leplanner":                       # dropped: no checkpoint, published numbers not reproduced
            continue
        r["k_info"] = k_info(r)
        if r["method"] == "skimo":
            r["group"] = "D"
        runs.append(r)
    return runs


def _grid(D, ts, es, nmax):
    X = np.full((len(ts), len(es), nmax), np.nan)
    for i, t in enumerate(ts):
        for j, e in enumerate(es):
            if (t, e) in D:
                v = D[(t, e)]; X[i, j, :len(v)] = v
    return X


def hboot(A, B, R=2000, seed=0):
    """A, B: {(train_seed, eval_seed): episode success array}. Returns (A - B, lo, hi) in percent, or None.
    Each draw resamples train seeds of each method independently, then eval seeds (shared), then episodes within each
    eval seed (shared indices, so the comparison is paired). Missing (train, eval) runs are skipped."""
    es = sorted({e for _, e in A} & {e for _, e in B})
    if not es:
        return None
    tsA = sorted({t for t, _ in A}); tsB = sorted({t for t, _ in B})
    n_e = np.array([len(next(v for (t, e2), v in A.items() if e2 == e)) for e in es])
    nmax = int(n_e.max())
    XA, XB = _grid(A, tsA, es, nmax), _grid(B, tsB, es, nmax)

    def stat(XA_, XB_, mask):                                   # (..., ts, es, ep) -> mean difference
        with np.errstate(invalid="ignore", divide="ignore"):
            ma = np.nanmean(np.where(mask[..., None, :, :], XA_, np.nan), -1)
            mb = np.nanmean(np.where(mask[..., None, :, :], XB_, np.nan), -1)
            ma, mb = np.nanmean(ma, -2), np.nanmean(mb, -2)     # over train seeds -> (..., es)
            ok = ~np.isnan(ma) & ~np.isnan(mb)
            d = np.where(ok, ma - mb, 0).sum(-1) / np.maximum(ok.sum(-1), 1)
            return np.where(ok.sum(-1) > 0, d, np.nan)            # draws with no shared eval seed are dropped

    full = np.arange(nmax)[None, :] < n_e[:, None]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pt = float(stat(XA, XB, full))
        g = np.random.default_rng(seed)
        ta = g.integers(0, len(tsA), (R, len(tsA))); tb = g.integers(0, len(tsB), (R, len(tsB)))
        ee = g.integers(0, len(es), (R, len(es)))
        idx = np.floor(g.random((R, len(es), nmax)) * n_e[ee][..., None]).astype(int)
        mask = np.arange(nmax)[None, None, :] < n_e[ee][..., None]                       # (R, es, ep)
        SA = XA[ta[:, :, None, None], ee[:, None, :, None], idx[:, None, :, :]]          # (R, ts, es, ep)
        SB = XB[tb[:, :, None, None], ee[:, None, :, None], idx[:, None, :, :]]
        diffs = stat(SA, SB, mask)
    diffs = diffs[~np.isnan(diffs)]
    if np.isnan(pt) or len(diffs) < R // 2:
        return None
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return 100 * pt, 100 * lo, 100 * hi


ICSP_VARIANTS = [("icsp", "ICSP (oracle k)"), ("icsp,k=none,horizon=max", "ICSP, no k, fixed horizon"),
                 ("icsp,k=est,horizon=nominal", "ICSP, estimated k"), ("icsp,k=none", "ICSP, no k (deadline horizon)")]


def headline(task, by, meta):
    """Per setting: each ICSP variant against the best planning baseline (groups A+B; chosen on the eval seeds, which
    favours the baseline), the best k-free planning baseline and the best model-free reference (group C)."""
    out = ["## Headline: ICSP variants vs the best baseline in each setting", "",
           "Best baselines are picked on these same eval seeds (an optimistic choice for the baselines).", "",
           "| setting | ICSP variant | k info | success | best planner baseline (A+B) | Δ [95% CI] | "
           "best k-free planner baseline | Δ [95% CI] | best model-free (C) | Δ [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for setting in sorted(s for t, s in by if t == task):
        key = (task, setting); M = by[key]
        names = [n for n in M if not n.startswith("tune:") and not n.endswith(",repro")]
        mean = {n: np.mean([v.mean() for v in M[n].values()]) for n in names}
        grp = {n: meta[key][n][0]["group"] for n in names}; kin = {n: meta[key][n][0]["k_info"] for n in names}
        base = [n for n in names if grp[n] in "AB" and not n.startswith("icsp")]
        free = [n for n in base if kin[n] == "-"] if "b200" not in setting or "standard" not in setting else \
            [n for n in base if "k" not in kin[n].split("+")]
        cref = [n for n in names if grp[n] == "C"]
        pick = lambda L: max(L, key=lambda n: mean[n]) if L else None
        bb, bf, bc = pick(base), pick(free), pick(cref)

        def cell(v, b):
            if b is None:
                return "-", "-"
            d = hboot(M[v], M[b])
            return f"{b} ({100 * mean[b]:.1f})", ("-" if d is None else
                                                  f"{d[0]:+.1f}{'*' if d[1] > 0 or d[2] < 0 else ''} [{d[1]:+.1f}, {d[2]:+.1f}]")
        for v, label in ICSP_VARIANTS:
            if v in M:
                c1, c2, c3 = cell(v, bb), cell(v, bf), cell(v, bc)
                out.append(f"| {setting} | {label} | {kin[v]} | {100 * mean[v]:.1f} | {c1[0]} | {c1[1]} | {c2[0]} | {c2[1]} | "
                           f"{c3[0]} | {c3[1]} |")
    return out + [""] if len(out) > 5 else []


NEIGHBOURS = ["sage", "sage,k=est", "leflow", "leflow_rel", "skimo,cost=min", "skimo,cost=last"]


def neighbours(task, by):
    """Each ICSP variant against SAGE, LeFlow (ours and released) and SkiMo (tuned configs) in every setting where they ran."""
    out = ["## ICSP vs SAGE, LeFlow and SkiMo", "",
           "Cells: neighbour success, then ICSP variant − neighbour [95% CI]. SAGE uses the oracle remaining offset unless "
           "marked k=est; LeFlow and SkiMo use no k; leflow_rel is the authors' checkpoint; SkiMo plans with its own "
           "learned skill dynamics.", ""]
    rows = []
    for setting in sorted(s for t, s in by if t == task):
        M = by[(task, setting)]
        nb = [n for n in NEIGHBOURS if n in M]
        if not nb:
            continue
        rows.append((setting, nb, M))
    if not rows:
        return []
    for setting, nb, M in rows:
        mean = lambda n: 100 * np.mean([v.mean() for v in M[n].values()])
        out += [f"**{setting}**", "", "| ICSP variant | success | " + " | ".join(f"{n} ({mean(n):.1f})" for n in nb) + " |",
                "|---|---|" + "---|" * len(nb)]
        for v, label in ICSP_VARIANTS:
            if v not in M:
                continue
            cells = []
            for n in nb:
                d = hboot(M[v], M[n])
                cells.append("-" if d is None else f"{d[0]:+.1f}{'*' if d[1] > 0 or d[2] < 0 else ''} [{d[1]:+.1f}, {d[2]:+.1f}]")
            out.append(f"| {label} | {mean(v):.1f} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def reproduction(task, by):
    """Stage R (default configs; a run renamed '<name>,repro' if the tuned config differs) vs the published table."""
    out = ["## Reproduction of the published held-out table (seeds 47-51)", "",
           "| method | offset | published | this run (mean over train seeds) | train seeds |", "|---|---|---|---|---|"]
    for m, pub in PUBLISHED.items():
        if task not in pub:
            continue
        for i, o in enumerate((25, 50, 100)):
            M = by.get((task, f"standard_off{o}_b{2 * o}"), {})
            v = M.get(m + ",repro") or M.get(m)
            if v:
                out.append(f"| {m} | {o} | {pub[task][i]:.1f} | {100 * np.mean([x.mean() for x in v.values()]):.1f} | "
                           f"{len({t for t, _ in v})} |")
    return out + [""] if len(out) > 4 else []


def tuning(task, by):
    """Design-seed tuning runs (seeds 42, 43; offset 50; train seed 0)."""
    M = by.get((task, "standard_off50_b100"), {})
    names = sorted(n for n in M if n.startswith("tune:"))
    if not names:
        return []
    out = ["## Tuning on design seeds 42, 43 (offset 50, train seed 0)", "", "| method | config | success |", "|---|---|---|"]
    for n in names:
        _, m, ex = n.split(":", 2)
        out.append(f"| {m} | {ex} | {100 * np.mean([x.mean() for x in M[n].values()]):.1f} |")
    return out + [""]


def fmt(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("ICSP_RESULTS", str(ROOT / "results")))
    ap.add_argument("--ref", default="icsp")
    args = ap.parse_args()
    runs = load(args.results)
    with open(os.path.join(args.results, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore"); w.writeheader()
        for r in sorted(runs, key=lambda r: (r["task"], r["setting"], r["name"], r["train_seed"], r["eval_seed"])):
            w.writerow(r)
    by = defaultdict(lambda: defaultdict(dict))            # (task, setting) -> name -> {(ts, es): successes}
    meta = defaultdict(dict)
    for r in runs:
        key = (r["task"], r["setting"])
        by[key][r["name"]][(r["train_seed"], r["eval_seed"])] = np.asarray(r["episode_successes"], float)
        meta[key].setdefault(r["name"], []).append(r)
    for task in sorted({k[0] for k in by}):
        lines = [f"# {task}", "", f"Success in %, mean over train seeds x eval seeds x episodes. `{args.ref} − method` is the "
                 "difference in success points with a hierarchical paired bootstrap 95% CI (positive: the reference is "
                 "ahead; * = CI excludes 0). Blocks and wall-clock are per env replan. k info: what the method knows "
                 "about the time to goal (k = oracle steps-to-go; budget = a horizon derived from the episode budget, "
                 "which is 2k in the standard protocol; est = regressed from the two latents; - = nothing). NN dist = "
                 "mean squared distance from planned latents to the nearest bank latent.", ""]
        for setting in sorted(s for t, s in by if t == task):
            key = (task, setting); M = by[key]
            lines += [f"## {setting}", "",
                      f"| group | method | k info | success | runs | {args.ref} − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |",
                      "|---|---|---|---|---|---|---|---|---|"]
            order = sorted((n for n in M if not n.startswith("tune:") and not n.endswith(",repro")),
                           key=lambda nme: (meta[key][nme][0]["group"], nme))
            if not order:
                lines = lines[:-4]; continue
            ref = M.get(args.ref)
            for grp in ("A", "B", "D", "C"):
                for nme in order:
                    rs = meta[key][nme]
                    if rs[0]["group"] != grp:
                        continue
                    succ = 100 * np.mean([v.mean() for v in M[nme].values()])
                    d = hboot(ref, M[nme]) if (ref is not None and nme != args.ref) else None
                    ds = "-" if d is None else f"{d[0]:+.1f}{'*' if d[1] > 0 or d[2] < 0 else ''} [{d[1]:+.1f}, {d[2]:+.1f}]"
                    bl = np.mean([r["blocks_per_replan"] for r in rs]); wl = np.mean([r["wall_per_replan"] for r in rs])
                    nnp = [r["nn_plan"] for r in rs if r.get("nn_plan") is not None]
                    lines.append(f"| {grp} | {nme} | {rs[0]['k_info']} | {succ:.1f} | {len(rs)} | {ds} | {bl:.0f} | {wl:.3f} | "
                                 f"{fmt(np.mean(nnp)) if nnp else '-'} |")
                if grp == "B" and any(meta[key][n][0]["group"] == "D" for n in order):
                    lines.append("| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |")
                if grp == "D":
                    lines.append("| | *model-free references (no planning)* | | | | | | | |")
            nnr = [r["nn_real"] for rs in meta[key].values() for r in rs if r.get("nn_real") is not None]
            lines += ["", f"NN distance of real observed latents (reference): {fmt(np.mean(nnr)) if nnr else '-'}", ""]
        lines = lines[:4] + headline(task, by, meta) + neighbours(task, by) + lines[4:] + reproduction(task, by) + tuning(task, by)
        open(os.path.join(args.results, f"summary_{task}.md"), "w").write("\n".join(lines))
        print(f"wrote summary_{task}.md")


if __name__ == "__main__":
    main()
