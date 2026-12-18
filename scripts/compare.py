"""Head-to-head comparison with published methods on their own draws, the long-horizon ranking, and compute.

    python scripts/compare.py            -> results/COMPARISON.md

Inputs (all written by scripts/evaluate.py):
  results_protocol/   LeFlow's draws (LeWM sampler, seeds 42-46, offset 25, budget 50) and Cube at budget = offset
  results_sage/       SAGE's released query manifests (seeds 32/42/52, H = 25..150; PushT budget 2H, Cube budget H);
                      ICSP, SPiRL and SkiMo there are trained on SAGE's training split only (banks_sagesplit/)
  results/            our main protocol (seeds 47-51, budget 2 x offset) incl. the released LeFlow ('leflow_rel')
  results_fullsplit/  ICSP on PushT trained on the full training split (bank-size check)
  results_timing/     every method on one H100, Cube and PushT offset 100, seed 47, train seed 0 (time and memory)
Published numbers: SAGE's data/paper_results.json (success counts out of 150) and LeFlow's Table 1.
"""
import glob, json, os
from collections import defaultdict
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
SAGE_RESULTS = Path(os.environ.get("ICSP_EXT", Path(__file__).resolve().parent.parent / "ext")) / "SAGE/data/paper_results.json"
H = (25, 50, 75, 100, 125, 150)
LEFLOW_PUB = {"tworoom": (100.0, 0.0), "pusht": (95.2, 3.0), "reacher": (86.8, 4.8), "cube": (100.0, 0.0)}
LEWM_CEM_PUB = {"tworoom": (82.0, 2.0), "pusht": (89.3, 6.4), "reacher": (68.0, 9.2), "cube": (73.3, 9.0)}
ICSP = [("icsp", "ICSP (oracle k)"), ("icsp,k=none,horizon=max", "ICSP, no k"), ("icsp,k=est,horizon=nominal", "ICSP, estimated k")]
# trained parameters (millions) of the components each method uses at test time (counted from the checkpoints)
PARAMS = {"icsp": "3.0-3.3", "icsp,k=none,horizon=max": "3.0-3.3", "icsp,k=est,horizon=nominal": "4.6-5.0 (prior + k regressor)",
          "lewm": "0", "spirl,horizon=max": "2.6-2.8", "vq,horizon=max": "4.5-4.7", "gcbc_warm": "2.7", "gcbc_seeded": "2.7",
          "sage": "6.2-7.4 (ours); 34.3-34.5 (released)", "sage,k=est": "7.8-9.0 (ours + k regressor)", "leflow": "6.0 (ours)",
          "leflow_rel": "14.1 (released)", "skimo": "5.1-5.4 (prior + dynamics)", "icsp,k=none,horizon=max,budget_frac=0.25": "3.0-3.3", "retrieval": "0 (reads the 600k-frame bank)",
          "prior_bon,k=none": "3.0-3.3", "cem": "0", "icem": "0", "mppi": "0",
          "cem_bank": "0 (reads the bank)", "cem_manifold": "0 (reads the bank)", "gcbc": "2.7", "iql": "2.9", "hiql": "3.0"}


def load(d):
    """(task, setting, name) -> {(train_seed, eval_seed): success array}; plus metadata of one run per key."""
    S, meta = defaultdict(dict), {}
    for f in glob.glob(str(ROOT / d / "*" / "*" / "*" / "ts*_es*.json")):
        r = json.load(open(f)); k = (r["task"], Path(f).parent.parent.name, Path(f).parent.name)
        S[k][(r["train_seed"], r["eval_seed"])] = np.asarray(r["episode_successes"], float)
        meta.setdefault(k, []).append(r)
    return S, meta


def mean(runs, seeds=None):
    v = [x.mean() for (t, e), x in runs.items() if seeds is None or e in seeds]
    return 100 * np.mean(v) if v else np.nan


def boot_vs_counts(runs, k, n, R=4000, seed=0):
    """ICSP runs (train seed x query) vs a published count k/n on the same queries, unpaired: resample ICSP's train
    seeds and queries, and the published method's queries (binomial). Returns diff, lo, hi in points."""
    g = np.random.default_rng(seed)
    ts = sorted({t for t, _ in runs}); X = np.stack([np.concatenate([runs[(t, e)] for e in sorted({e for _, e in runs})]) for t in ts])
    a = X[g.integers(0, len(ts), (R, len(ts)))]                                   # (R, ts, q)
    q = g.integers(0, X.shape[1], (R, X.shape[1]))
    A = np.take_along_axis(a, q[:, None, :].repeat(len(ts), 1), 2).mean((1, 2))
    B = g.binomial(n, k / n, R) / n
    d = 100 * (A - B)
    return 100 * (X.mean() - k / n), *np.percentile(d, [2.5, 97.5])


def fmt_ci(d):
    return f"{d[0]:+.1f}{'*' if d[1] > 0 or d[2] < 0 else ''} [{d[1]:+.1f}, {d[2]:+.1f}]"


def leflow_section(P):
    out = ["## 1. LeFlow's draws (seeds 42-46, offset 25, budget 50)", "",
           "Same draws as LeFlow's Table 1 (LeWM's sampler). Seeds 42 and 43 were also used to tune every method here, "
           "so the clean comparison is seeds 44-46 (second number). LeFlow (released) is the authors' checkpoint run in "
           "our harness; it was trained on a random 90% of each dataset, which may include these episodes.", "",
           "| task | " + " | ".join(l for _, l in ICSP) + " | LeWM (tuned) | LeWM (default) | LeFlow (released) | LeFlow (published) | LeWM+CEM (published) |",
           "|---|" + "---|" * (len(ICSP) + 5)]
    for t in ("pusht", "cube", "reacher", "tworoom"):
        key = lambda n: P.get((t, "standard_off25_b50", n))
        cell = lambda n: "-" if key(n) is None else f"{mean(key(n)):.1f} / {mean(key(n), (44, 45, 46)):.1f}"
        out.append(f"| {t} | " + " | ".join(cell(n) for n, _ in ICSP) + f" | {cell('lewm')} | {cell('lewm_default')} | "
                   f"{cell('leflow_rel')} | {LEFLOW_PUB[t][0]:.1f} ± {LEFLOW_PUB[t][1]:.1f} | {LEWM_CEM_PUB[t][0]:.1f} ± {LEWM_CEM_PUB[t][1]:.1f} |")
    return out + [""]


def sage_section(Sg, S6=None):
    pub = {r["id"]: r["historical_counts"] for r in json.load(open(SAGE_RESULTS))}
    rows = [("SAGE visual-only (published)", lambda t: pub[f"visual_{t}"], "sage"),
            ("SAGE state-assisted (published)", lambda t: pub[f"{t}_sage"], "reported"),
            ("Base LeWM (published)", lambda t: {**pub[f"{t}_base_short"], **pub[f"{t}_base_matched"]}, "reported")]
    out = ["## 2. SAGE's exact queries (seeds 32/42/52 x 50 per horizon; PushT budget 2H, Cube budget H)", "",
           "ICSP, SPiRL and SkiMo are trained on SAGE's training split only (no test-split episode in their bank). "
           "Published rows are success counts from SAGE's released `paper_results.json`. Δ = ICSP − SAGE visual-only "
           "[95% CI, unpaired bootstrap over train seeds and queries]; * = CI excludes 0.", ""]
    for t in ("pusht", "cube"):
        mult = 2 if t == "pusht" else 1
        st = lambda h: f"sage_off{h}_b{mult * h}"
        out += [f"**{t}**", "", "| method | " + " | ".join(f"H{h}" for h in H) + " | mean |", "|---|" + "---|" * (len(H) + 1)]
        for name, src, tag in rows:
            c = src(t); v = [100 * c[f"{tag}/H{h}"][0] / c[f"{tag}/H{h}"][1] for h in H]
            out.append(f"| {name} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {np.mean(v):.1f} |")
        for n, l in ICSP + [("spirl,horizon=max", "SPiRL-style, no k"), ("skimo,cost=min", "SkiMo (learned dynamics)"),
                            ("leflow_rel", "LeFlow (released)"), ("lewm_default", "LeWM (ours, default CEM)")]:
            v = [mean(Sg[(t, st(h), n)]) if (t, st(h), n) in Sg else np.nan for h in H]
            out.append(f"| {l} | " + " | ".join("-" if np.isnan(x) else f"{x:.1f}" for x in v) + f" | {np.nanmean(v):.1f} |")
        vis = pub[f"visual_{t}"]
        for n, l in ICSP:
            cells = []
            for h in H:
                if (t, st(h), n) not in Sg:
                    cells.append("-"); continue
                k, m = vis[f"sage/H{h}"]
                cells.append(fmt_ci(boot_vs_counts(Sg[(t, st(h), n)], k, m)))
            out.append(f"| Δ {l} vs SAGE visual | " + " | ".join(cells) + " | |")
        if t == "pusht" and S6:
            out += ["", "Same queries, learned components trained on the first 600k frames of SAGE's training split (the "
                    "main bank's 600k rule applied to SAGE's split; see section 6):", "",
                    "| method | " + " | ".join(f"H{h}" for h in H) + " | mean |", "|---|" + "---|" * (len(H) + 1)]
            for n, l in ICSP + [("spirl,horizon=max", "SPiRL-style, no k"), ("skimo,cost=min", "SkiMo (learned dynamics)")]:
                v = [mean(S6[(t, st(h), n)]) if (t, st(h), n) in S6 else np.nan for h in H]
                out.append(f"| {l} | " + " | ".join("-" if np.isnan(x) else f"{x:.1f}" for x in v) + f" | {np.nanmean(v):.1f} |")
            for n, l in ICSP:
                cells = []
                for h in H:
                    k, m = vis[f"sage/H{h}"]
                    cells.append(fmt_ci(boot_vs_counts(S6[(t, st(h), n)], k, m)) if (t, st(h), n) in S6 else "-")
                out.append(f"| Δ {l} vs SAGE visual | " + " | ".join(cells) + " | |")
        out.append("")
    return out


LONG = [("cube", "standard_off100_b200"), ("cube", "standard_off150_b300"), ("cube", "standard_off200_b400"),
        ("pusht", "standard_off100_b200"), ("pusht", "standard_off150_b300"), ("reacher", "standard_off150_b300"),
        ("reacher", "standard_off200_b400"), ("tworoom", "standard_off100_b200")]


DROPPED = ("leplanner",)                                      # no checkpoint, published numbers not reproduced


def is_ablation(n):
    return n.startswith("icsp") and n not in dict(ICSP)


def long_section(M, meta):
    from report import k_info
    names = sorted({n for (t, s, n) in M if (t, s) in LONG and not n.startswith("tune:") and not n.endswith(",repro")
                    and not is_ablation(n) and n.split(",")[0] not in DROPPED})
    full = [n for n in names if all((t, s, n) in M for t, s in LONG)]
    out = ["## 3. Long horizons on our protocol (seeds 47-51, budget 2 x offset, 3 train seeds)", "",
           "Success in %. Every method uses the same frozen LeWM, the same 600k-frame bank (eval episodes excluded) and "
           "the same success test. Only methods run at all eight long settings are ranked. 'knows' = what the method "
           "uses about the time to goal: k (oracle steps-to-go), budget (a horizon from the episode budget, which is 2k "
           "here), est (regressed), - (nothing).", "",
           "| rank | method | knows | " + " | ".join(f"{t} {s.split('_')[1][3:]}" for t, s in LONG) + " | mean |",
           "|---|---|---|" + "---|" * (len(LONG) + 1)]
    rows = sorted(((np.mean([mean(M[(t, s, n)]) for t, s in LONG]), n) for n in full), reverse=True)
    for i, (mu, n) in enumerate(rows, 1):
        kk = sorted({k_info(r) for t, s in LONG for r in meta[(t, s, n)]})
        out.append(f"| {i} | {n} | {'/'.join(kk)} | " + " | ".join(f"{mean(M[(t, s, n)]):.1f}" for t, s in LONG) + f" | {mu:.1f} |")
    part = [n for n in names if n not in full and n.split(",")[0] in ("leflow_rel",)]
    for n in part:
        out.append(f"| - | {n} (partial) | - | " + " | ".join(f"{mean(M[(t, s, n)]):.1f}" if (t, s, n) in M else "-" for t, s in LONG) + " | |")
    return out + [""]


def compute_section(Tm, M):
    out = ["## 4. Compute: one H100, offset 100, eval seed 47 (50 episodes), train seed 0", "",
           "Blocks = frozen-LeWM predictor block evaluations per replan (counted). Plan time per episode = total solver "
           "wall-clock / 50 (episodes end at success, so better planners also stop earlier). Peak memory = peak GPU "
           "memory allocated during a solve, LeWM weights included. Params = trained parameters used at test time. "
           "`budget_frac=0.25` is the single-iteration (13%) setting of section 5.", ""]
    for t in ("cube", "pusht"):
        out += [f"**{t}**", "", "| method | success (seed 47) | blocks / replan | ms / replan | replans / episode | plan s / episode | peak GPU GB | trained params (M) |",
                "|---|---|---|---|---|---|---|---|"]
        rows = []
        for (tt, s, n), rs in Tm.items():
            if tt != t:
                continue
            r = rs[0]
            rows.append((r["success_rate"], n, r["blocks_per_replan"], 1000 * r["wall_per_replan"],
                         r.get("wall_total", r["wall_per_replan"] * r["env_solves"]) / r["n"], r.get("peak_mem_gb", np.nan),
                         r["env_solves"] / r["n"]))
        for sr, n, b, ms, pe, pk, rp in sorted(rows, key=lambda x: -x[0]):
            if n.split(",")[0] in DROPPED:
                continue
            p = PARAMS.get(n, PARAMS.get(n.split(",")[0], "?"))
            out.append(f"| {n} | {sr:.0f} | {b:,.0f} | {ms:.0f} | {rp:.1f} | {pe:.2f} | {pk:.2f} | {p} |")
        out.append("")
    return out


def sweep_section(M):
    out = ["## 5. ICSP at a fraction of LeWM's budget (no k; seeds 47-51, 3 train seeds)", "",
           "With the 20-block horizon one CEM iteration over 300 skill chains costs 6,020 predictor blocks, 13% of "
           "LeWM's 45,000. `--budget_frac` 0.1 and 0.25 both round to that single iteration (the planner always runs at "
           "least one), so their runs are identical and are shown once.", "",
           "| setting | ICSP, 13% budget | ICSP, 100% budget | LeWM, 100% | best other method at 100% (name) |", "|---|---|---|---|---|"]
    for t, s in [("cube", "standard_off100_b200"), ("cube", "standard_off200_b400"), ("pusht", "standard_off100_b200"),
                 ("pusht", "standard_off150_b300")]:
        g = lambda n: mean(M[(t, s, n)]) if (t, s, n) in M else np.nan
        others = {n: mean(r) for (tt, ss, n), r in M.items() if (tt, ss) == (t, s) and not n.startswith("icsp")
                  and not n.startswith("tune:") and not n.endswith(",repro") and n.split(",")[0] not in DROPPED + ("skimo",)}
        best = max(others, key=others.get) if others else None
        out.append(f"| {t} {s.split('_')[1]} | {g('icsp,k=none,horizon=max,budget_frac=0.25'):.1f} | "
                   f"{g('icsp,k=none,horizon=max'):.1f} | {g('lewm'):.1f} | {others.get(best, np.nan):.1f} ({best}) |")
    return out + ["", "SkiMo is excluded from 'best other' because it plans with its own dynamics model.", ""]


def bank_section(M, F, S6, Sg):
    out = ["## 6. Training data: ICSP on PushT with three banks", "",
           "All banks exclude every eval episode. '600k file order' is the main bank (first 600k eligible frames). "
           "'600k SAGE split' is the first 600k frames of SAGE's training split. 'full SAGE split' is all of SAGE's "
           "training split (1.63M frames). Same hyperparameters (tuned on the main bank) in all three.", "",
           "| test | variant | 600k file order | 600k SAGE split | full SAGE split |", "|---|---|---|---|---|"]
    g = lambda D, k: f"{mean(D[k]):.1f}" if k in D else "-"
    for o in (25, 50, 100, 150):
        s = f"standard_off{o}_b{2 * o}"
        for n, l in ICSP[:2]:
            out.append(f"| ours, offset {o} | {l} | {g(M, ('pusht', s, n))} | {g(S6, ('pusht', s, n))} | {g(F, ('pusht', s, n))} |")
    for h in (100, 150):
        s = f"sage_off{h}_b{2 * h}"
        for n, l in ICSP[:2]:
            out.append(f"| SAGE queries, H{h} | {l} | (leaks) | {g(S6, ('pusht', s, n))} | {g(Sg, ('pusht', s, n))} |")
    return out + ["", "The main bank holds 139 of the 601 episodes in SAGE's PushT queries, so it cannot be used on them.", ""]


def main():
    P, _ = load("results_protocol"); Sg, _ = load("results_sage"); M, Mm = load("results")
    F, _ = load("results_fullsplit"); _, Tm = load("results_timing"); S6, _ = load("results_split600k")
    lines = ["# ICSP against published planners on their own draws, long horizons, and compute", ""]
    lines += leflow_section(P) + sage_section(Sg, S6) + long_section(M, Mm) + compute_section(Tm, M) + sweep_section(M) + bank_section(M, F, S6, Sg)
    open(ROOT / "results" / "COMPARISON.md", "w").write("\n".join(lines))
    print("wrote results/COMPARISON.md")


if __name__ == "__main__":
    main()
