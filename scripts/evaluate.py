"""Evaluate ICSP or a baseline on frozen LeWM, with LeWM's goal-reaching protocol.

    python scripts/evaluate.py cube --method icsp --offset 50 --seeds 42-46
    python scripts/evaluate.py cube --method lewm --offset 50 --seeds 42-46
    python scripts/evaluate.py cube --method gcbc --offset 50 --seeds 42-46

The goal is the frame `offset` steps ahead in a held-out episode, the episode budget is 2 * offset steps, and each
(method, seed) writes results/<task>_off<offset>/<method>/seed<seed>.json with per-episode success.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import stable_worldmodel as swm
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from icsp import common as C
from icsp import ICSPSolver, ICSPPolicy, GCBCSolver, LeWMCost, train_gcbc, train_prior

AUTOCORR_THRESHOLD = 0.5     # behavioural data (demonstrations) above, exploration data (random actions) below


def build_solver(args, jepa, bank, fs, offset, budget):
    common = dict(model=jepa, batch_size=10, num_samples=300, var_scale=1.0, n_steps=30, topk=30, device="cuda",
                  seed=args.seed_now)
    bd = C.banks_dir()
    if args.method == "lewm":
        return swm.solver.CEMSolver(**dict(common, model=LeWMCost(jepa))), None, dict(horizon=5, receding_horizon=5)
    if args.method == "gcbc":
        bc = train_gcbc(bank, fs, out=bd / f"{args.task}_gcbc.pt")
        return GCBCSolver(jepa, bc, horizon=1), None, dict(horizon=1, receding_horizon=1)
    kind = args.prior
    if kind == "auto":
        kind = "feedback" if C.action_autocorr(bank) > AUTOCORR_THRESHOLD else "chunk"
    dz = args.dz or (16 if kind == "feedback" else 64)
    prior = train_prior(bank, fs, kind=kind, dz=dz, beta=0.03, out=bd / f"{args.task}_{kind}_dz{dz}.pt")
    deadline = budget if kind == "feedback" else None   # behavioural data: plan to the episode deadline
    solver = ICSPSolver(**common, jepa=jepa, prior=prior, offset=offset, fs=fs, Hmax=20, deadline=deadline)
    return solver, (prior if kind == "feedback" else None), dict(horizon=5, receding_horizon=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(C.TASKS))
    ap.add_argument("--method", default="icsp", choices=["icsp", "lewm", "gcbc"])
    ap.add_argument("--prior", default="auto", choices=["auto", "feedback", "chunk"])
    ap.add_argument("--dz", type=int, default=None)
    ap.add_argument("--offset", type=int, default=50)
    ap.add_argument("--budget", type=int, default=None, help="episode step budget (default 2 * offset)")
    ap.add_argument("--seeds", default="42-46")
    ap.add_argument("--num_eval", type=int, default=50)
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default=None, help="result folder name (default: the method)")
    ap.add_argument("--video", default=None, help="directory for one mp4 per episode")
    args = ap.parse_args()
    cfg = C.load_cfg(args.task)
    offset, budget = args.offset, args.budget or 2 * args.offset
    cfg.eval.num_eval = args.num_eval; cfg.world.max_episode_steps = 2 * budget
    dataset = C.load_dataset(cfg); process = C.fit_scalers(dataset, cfg)
    transform = {"pixels": C.img_transform(cfg.eval.img_size), "goal": C.img_transform(cfg.eval.img_size)}
    jepa = C.load_lewm(args.task)
    bank = C.load_bank(args.task) if args.method != "lewm" else None
    fs = cfg.plan_config.action_block
    out_dir = Path(args.out) / f"{args.task}_off{offset}" / (args.name or args.method)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in C.parse_seeds(args.seeds):
        out = out_dir / f"seed{seed}.json"
        if out.exists():
            print(f"[skip] {out}"); continue
        args.seed_now = seed
        solver, fb, hz = build_solver(args, jepa, bank, fs, offset, budget)
        pc = dict(cfg.plan_config); pc.update(hz)
        if args.method == "icsp":
            policy = ICSPPolicy(solver=solver, config=swm.PlanConfig(**pc), process=process, transform=transform,
                                jepa=jepa, feedback_prior=fb)
        else:
            policy = swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(**pc), process=process, transform=transform)
        world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(224, 224))   # fresh envs per seed
        world.set_policy(policy)
        eps, starts = C.eval_episodes(dataset, seed, offset, args.num_eval)
        t0 = time.time()
        m = world.evaluate(dataset=dataset, start_steps=np.asarray(starts).tolist(), goal_offset=offset, eval_budget=budget,
                           episodes_idx=np.asarray(eps).tolist(),
                           callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
                           video=(Path(args.video) / f"{args.task}_off{offset}_{args.method}_seed{seed}") if args.video else None)
        res = dict(task=args.task, method=args.method, seed=seed, offset=offset, budget=budget,
                   success_rate=float(m["success_rate"]),
                   episode_successes=np.asarray(m["episode_successes"]).astype(bool).tolist(),
                   episodes=np.asarray(eps).tolist(), time_s=time.time() - t0)
        json.dump(res, open(out, "w"))
        world.close()
        print(f"[eval] {args.task} offset={offset} {args.method} seed={seed}: {res['success_rate']:.1f}% "
              f"({res['time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
