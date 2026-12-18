"""Train the learned components of ICSP and of the baselines on a task's bank, for several seeds.

    python scripts/train.py cube --seeds 0 1 2 --what prior gcbc gcbc_k iql hiql
Components (cached in $ICSP_BANKS; existing files are reused):
  prior          ICSP skill prior (mode from the action-autocorrelation rule; dz 16 closed loop, 64 chunked)
  prior_nok      same, without the steps-to-go input              prior_alt   the other decoder mode
  prior_H3/H8    3 or 8 blocks per code                           spirl       no goal and no k (state-conditioned)
  vq             TAP-style discrete action codes                  kreg        steps-to-go regressor
  gcbc, gcbc_k   GCBC without / with k (goals up to 100 steps)    gcbc200, gcbc_k200: goals up to 200 steps
  iql, hiql      GCIQL and HIQL
  sage           SAGE subgoal generator + GMM option prior        leflow      LeFlow latent-path flow + inverse dynamics
  leplanner      LePlanner refiner (trained through frozen LeWM)  skimo       skill dynamics on the SPiRL prior's codes
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from icsp import common as C
from icsp.priors import prior_name, train_prior, train_kreg, train_vq
from icsp.baselines import train_gcbc
from icsp.gcrl import train_gciql, train_hiql
from icsp.neighbours import train_leflow, train_leplanner, train_sage, train_skimo

_JEPA = {}


def _jepa(task):
    if task not in _JEPA:
        _JEPA[task] = C.load_lewm(task)
    return _JEPA[task]

AUTOCORR_THRESHOLD = 0.5


def prior_mode(bank):
    return "feedback" if C.action_autocorr(bank) > AUTOCORR_THRESHOLD else "chunk"


def default_dz(kind):
    return 16 if kind == "feedback" else 64


def component(task, what, bank, fs, seed, extra=None):
    """Train (or load) one component; returns the model. Shared by evaluate.py."""
    extra = extra or {}
    bd = C.banks_dir(); auto = prior_mode(bank)
    if what.startswith("prior") or what == "spirl":
        kind = auto
        if what == "prior_alt":
            kind = "chunk" if auto == "feedback" else "feedback"
        kind = extra.get("kind", kind)
        H = {"prior_H3": 3, "prior_H8": 8}.get(what, extra.get("H", 5))
        use_k = what != "prior_nok" and extra.get("use_k", True)
        use_goal = what != "spirl"
        dz = extra.get("dz") or default_dz(kind)
        return train_prior(bank, fs, kind=kind, H=H, dz=dz, beta=0.03, seed=seed, use_k=use_k, use_goal=use_goal,
                           out=bd / prior_name(task, kind, dz, H, use_k, seed, use_goal))
    if what == "vq":
        K = extra.get("K", 512)
        return train_vq(bank, fs, K=K, seed=seed, out=bd / f"{task}_vq_K{K}_s{seed}.pt")
    if what == "kreg":
        return train_kreg(bank, seed=seed, out=bd / f"{task}_kreg_s{seed}.pt")
    if what.startswith("gcbc"):
        kmax = extra.get("kmax", 200 if what.endswith("200") else 100)
        use_k = what.startswith("gcbc_k")
        return train_gcbc(bank, fs, kmax=kmax, seed=seed, use_k=use_k,
                          out=bd / f"{task}_gcbc{'_k' if use_k else ''}_km{kmax}_s{seed}.pt")
    if what == "iql":
        a = extra.get("alpha", 3.0); tau = extra.get("tau", 0.9)
        return train_gciql(bank, fs, alpha=a, tau=tau, seed=seed, out=bd / f"{task}_gciql_a{a:g}_t{tau:g}_s{seed}.pt")
    if what == "hiql":
        a = extra.get("alpha", 3.0); tau = extra.get("tau", 0.7)
        return train_hiql(bank, fs, alpha=a, tau=tau, seed=seed, out=bd / f"{task}_hiql_a{a:g}_t{tau:g}_s{seed}.pt")
    if what == "sage":
        return train_sage(bank, fs, seed=seed, out=bd / f"{task}_sage_s{seed}.pt")
    if what == "leflow":
        km = extra.get("kmax", 25)
        return train_leflow(bank, fs, _jepa(task), seed=seed, kmax=km, out=bd / f"{task}_leflow_km{km}_s{seed}.pt")
    if what == "leplanner":
        qm = extra.get("qmax", 5)
        return train_leplanner(bank, fs, _jepa(task), seed=seed, qmax=qm, out=bd / f"{task}_leplanner_q{qm}_s{seed}.pt")
    if what == "skimo":
        prior = component(task, "spirl", bank, fs, seed, extra)
        dz = extra.get("dz") or default_dz(extra.get("kind", auto))
        return prior, train_skimo(bank, fs, prior, seed=seed,
                                  out=bd / f"{task}_skimo_{extra.get('kind', auto)}_dz{dz}_s{seed}.pt")
    raise ValueError(what)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(C.TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--what", nargs="+", default=["prior"])
    ap.add_argument("--extra", default="{}", help='component options as JSON, e.g. \'{"kmax": 150}\'')
    args = ap.parse_args()
    import json
    extra = json.loads(args.extra)
    cfg = C.load_cfg(args.task); bank = C.load_bank(args.task); fs = cfg.plan_config.action_block
    print(f"[train] {args.task}: autocorr {C.action_autocorr(bank):.3f} -> {prior_mode(bank)}", flush=True)
    for w in args.what:
        for s in args.seeds:
            t0 = time.time(); component(args.task, w, bank, fs, s, dict(extra))
            print(f"[train] {args.task} {w} seed {s}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
