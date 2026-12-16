"""Success rates per setting, and ICSP minus each baseline with a paired bootstrap over episodes (95% CI).

    python scripts/summarize.py [--results results]
A '*' marks a difference whose CI excludes 0. Only seeds that both methods ran are compared.
"""
import argparse, glob, json, os
import numpy as np


def load(d):
    return {int(os.path.basename(f)[4:-5]): np.array(json.load(open(f))["episode_successes"], float)
            for f in glob.glob(os.path.join(d, "seed*.json"))}


def paired(a, b):
    S = sorted(set(a) & set(b))
    if not S:
        return None
    d = np.concatenate([a[s] for s in S]) - np.concatenate([b[s] for s in S])
    bs = np.random.default_rng(0).choice(len(d), (4000, len(d)))
    lo, hi = np.percentile(d[bs].mean(1), [2.5, 97.5]) * 100
    return 100 * d.mean(), lo, hi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); args = ap.parse_args()
    for setting in sorted(glob.glob(os.path.join(args.results, "*_off*"))):
        runs = {os.path.basename(m): load(m) for m in sorted(glob.glob(os.path.join(setting, "*"))) if os.path.isdir(m)}
        row = [f"{os.path.basename(setting):16s}"]
        for name, r in runs.items():
            if r:
                row.append(f"{name} {100 * np.concatenate(list(r.values())).mean():5.1f} ({len(r)} seeds)")
        ours = runs.get("icsp")
        if ours:
            for name, r in runs.items():
                if name != "icsp" and (p := paired(ours, r)):
                    row.append(f"icsp-{name} {p[0]:+.1f}{'*' if p[1] > 0 or p[2] < 0 else ''} [{p[1]:+.1f}, {p[2]:+.1f}]")
        print("  ".join(row))


if __name__ == "__main__":
    main()
