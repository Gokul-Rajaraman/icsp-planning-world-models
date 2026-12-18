"""Single entry point: every method, ablation and test is a flag. All planners use the frozen LeWM predictor and at
most LeWM's predictor budget per replan; block evaluations, wall-clock and the planned rollout's distance to the bank
are logged per run.

    python scripts/evaluate.py cube --method icsp --offset 50 --seeds 47-51 --train_seeds 0,1,2
    python scripts/evaluate.py cube --method cem --cost min --horizon deadline --offset 50 --seeds 47-51
    python scripts/evaluate.py cube --method icsp --k est --test cross --offset 50 --seeds 47-51

Methods
  A  training-free:  lewm (stable_worldmodel CEM + LeWM cost), cem, icem, mppi, cem_bank, cem_manifold, retrieval
  B  prior + LeWM:   gcbc_warm, gcbc_seeded, spirl, vq, icsp, prior_mean, prior_bon
     recent work:    sage, leflow, leplanner, skimo (icsp/neighbours.py; skimo plans with a learned skill dynamics model)
     released:       leflow_rel (the authors' LeFlow checkpoint, icsp/released.py; --n_prop sets its proposals)
  C  model-free:     gcbc, iql, hiql
Each run writes $ICSP_RESULTS/<task>/<test>_off<offset>_b<budget>/<name>/ts<train_seed>_es<eval_seed>.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from icsp import common as C
from icsp import tests as T
from icsp.baselines import BCWarmSolver, GCBCSolver, LeWMCost, PiMixCEM, PriorSolver, RetrievalSolver
from icsp.diag import BankNN, BlockCounter, PlanDiag
from icsp.gcrl import GCRLSolver
from icsp.neighbours import LeFlowSolver, LePlannerSolver, SAGESolver, SkiMoSolver
from icsp.planner import BankSegments, Planner
from icsp.policy import ICSPPolicy
from train import component, prior_mode

TRAINING_FREE = {"lewm", "cem", "icem", "mppi", "cem_bank", "cem_manifold", "retrieval"}
RELEASED = {"leflow_rel"}                       # authors' released checkpoints (one model, no train seeds)
PLANNING = {"lewm", "cem", "icem", "mppi", "cem_bank", "cem_manifold", "gcbc_warm", "gcbc_seeded", "spirl", "vq", "icsp",
            "sage", "leflow", "leplanner", "skimo", "leflow_rel"}
DEFAULTS = dict(cost=None, horizon=None, k="oracle", k_scale=1.0, exec="closed", select="mean", budget_frac=1.0,
                samples=300, topk=None, var_scale=1.0, prior_mode="auto", skill_len=5, dz=None, nn_lambda=1.0,
                icem_beta=2.0, mppi_temp=0.1, mppi_sigma=1.0, n_pi=24, pi_noise=0.3, bon_n=300, ret_m=256,
                bc_kmax=100, use_k=False, vq_smooth=0.5, vq_k=512, alpha=3.0, tau=None,
                n_prop=64, flow_kmax=25, lp_qmax=5, lp_m=1, skimo_h=4)


def auto_name(args):
    parts = [args.method]
    for k, v in DEFAULTS.items():
        a = getattr(args, k)
        if a is not None and a != v:
            parts.append(f"{k}={a}")
    return ",".join(parts)


def build(args, ctx):
    """Returns solver, plan-config overrides, feedback prior (or None)."""
    J, bank, fs, task, ts = ctx["jepa"], ctx["bank"], ctx["fs"], ctx["task"], ctx["train_seed"]
    offset, budget, seed = ctx["offset"], ctx["budget"], ctx["seed"]
    m = args.method
    topk = args.topk or max(1, args.samples // 10)
    common = dict(model=LeWMCost(J), batch_size=10, num_samples=args.samples, var_scale=args.var_scale, n_steps=30,
                  topk=topk, device="cuda", seed=seed)
    short = dict(horizon=5, receding_horizon=5)
    if m == "lewm":
        return swm.solver.CEMSolver(**common), short, None
    if m in ("cem", "icem", "mppi", "cem_bank", "cem_manifold"):
        kw = dict(update={"icem": "icem", "mppi": "mppi"}.get(m, "cem"), init="bank" if m == "cem_bank" else "gauss",
                  nn=ctx["nn"]() if m == "cem_manifold" else None, nn_lambda=args.nn_lambda if m == "cem_manifold" else 0.0,
                  bank_segments=ctx["segments"]() if m == "cem_bank" else None,
                  icem_beta=args.icem_beta, mppi_temp=args.mppi_temp, mppi_sigma=args.mppi_sigma)
        return Planner(**common, jepa=J, decision="actions", offset=offset, fs=fs, deadline=budget,
                       cost=args.cost or "last", horizon_mode=args.horizon or "short", select=args.select,
                       k_mode=args.k, k_scale=args.k_scale, budget_frac=args.budget_frac, **kw), short, None
    if m == "retrieval":
        s = RetrievalSolver(bank, fs, M=args.ret_m); s.jepa = J
        return s, dict(horizon=1, receding_horizon=1), None
    if m in ("gcbc", "gcbc_warm", "gcbc_seeded"):
        bc = component(task, "gcbc_k" if args.use_k else "gcbc", bank, fs, ts, {"kmax": args.bc_kmax})
        if m == "gcbc":
            return GCBCSolver(J, bc, 1, offset=offset), dict(horizon=1, receding_horizon=1), None
        if m == "gcbc_warm":
            return BCWarmSolver(swm.solver.CEMSolver(**common), J, bc, offset=offset), short, None
        return PiMixCEM(**common, jepa=J, bc=bc, n_pi=args.n_pi, pi_noise=args.pi_noise, offset=offset), short, None
    if m in ("iql", "hiql"):
        tau = args.tau or (0.9 if m == "iql" else 0.7)
        agent = component(task, m, bank, fs, ts, {"alpha": args.alpha, "tau": tau})
        return GCRLSolver(J, agent), dict(horizon=1, receding_horizon=1), None
    # ---- recent planners on frozen LeWM ----
    if m == "sage":
        sage = component(task, "sage", bank, fs, ts)
        kreg = component(task, "kreg", bank, fs, ts) if args.k == "est" else None
        return SAGESolver(J, sage, offset, fs, k_mode=args.k, kreg=kreg, topk=args.topk or 30, seed=seed), \
            dict(horizon=5, receding_horizon=5), None
    if m == "leflow_rel":
        from icsp.released import leflow_released
        return leflow_released(J, task, seed=seed, num_samples=args.n_prop), dict(horizon=5, receding_horizon=5), None
    if m == "leflow":
        flow = component(task, "leflow", bank, fs, ts, {"kmax": args.flow_kmax})
        return LeFlowSolver(J, flow, N=args.n_prop, seed=seed), dict(horizon=5, receding_horizon=5), None
    if m == "leplanner":
        lp, _ = component(task, "leplanner", bank, fs, ts, {"qmax": args.lp_qmax})
        return LePlannerSolver(J, lp), dict(horizon=5, receding_horizon=args.lp_m), None
    if m == "skimo":
        kind = prior_mode(bank) if args.prior_mode == "auto" else args.prior_mode
        prior, dyn = component(task, "skimo", bank, fs, ts, {"kind": kind, "H": args.skill_len, "dz": args.dz})
        s = SkiMoSolver(J, prior, dyn, Hs=args.skimo_h, S=args.samples, topk=args.topk or 30, cost=args.cost or "min",
                        seed=seed)
        return s, dict(horizon=prior.Hc, receding_horizon=prior.Hc), (prior if prior.feedback and args.exec == "closed" else None)
    # ---- skill priors ----
    auto = prior_mode(bank)
    kind = auto if args.prior_mode == "auto" else args.prior_mode
    extra = {"kind": kind, "H": args.skill_len, "dz": args.dz}
    if m == "vq":
        prior = component(task, "vq", bank, fs, ts, {"K": args.vq_k})
    elif m == "spirl":
        prior = component(task, "spirl", bank, fs, ts, extra)
    else:
        what = "prior_nok" if args.k == "none" else "prior"
        prior = component(task, what, bank, fs, ts, extra)
    if m in ("prior_mean", "prior_bon"):
        Hc = prior.Hc
        s = PriorSolver(J, prior, offset, mode="mean" if m == "prior_mean" else "bon", n=args.bon_n, seed=seed, Hc=Hc)
        return s, dict(horizon=Hc, receding_horizon=Hc), (prior if prior.feedback and args.exec == "closed" else None)
    kreg = component(task, "kreg", bank, fs, ts) if args.k == "est" else None
    behavioural = auto == "feedback"
    hmode = args.horizon or ("deadline" if behavioural else "nominal")
    planner = Planner(**common, jepa=J, prior=prior, decision="vq" if m == "vq" else "codes", offset=offset, fs=fs,
                      deadline=budget, cost=args.cost or "min", horizon_mode=hmode, select=args.select,
                      k_mode=args.k,                       # spirl / vq priors take no k: it only sets a nominal horizon
                      k_scale=args.k_scale, kreg=kreg, budget_frac=args.budget_frac, vq_smooth=args.vq_smooth)
    fb = prior if (getattr(prior, "feedback", False) and args.exec == "closed") else None
    return planner, short, fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(C.TASKS))
    ap.add_argument("--method", default="icsp")
    ap.add_argument("--test", default="standard", choices=["standard", "cross", "stitch", "perturb", "sage"])
    ap.add_argument("--offset", type=int, default=50)
    ap.add_argument("--budget", type=int, default=None, help="episode budget (default 2 * offset)")
    ap.add_argument("--seeds", default="47-51")
    ap.add_argument("--train_seeds", default="0,1,2")
    ap.add_argument("--num_eval", type=int, default=50)
    ap.add_argument("--name", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--cost", choices=["min", "last"]); ap.add_argument("--horizon", choices=["short", "deadline", "nominal", "max"])
    ap.add_argument("--k", default="oracle", choices=["oracle", "none", "est"]); ap.add_argument("--k_scale", type=float, default=1.0)
    ap.add_argument("--exec", default="closed", choices=["closed", "open"])
    ap.add_argument("--select", default="mean", choices=["mean", "best", "shoot"])
    ap.add_argument("--budget_frac", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=300); ap.add_argument("--topk", type=int, default=None)
    ap.add_argument("--var_scale", type=float, default=1.0)
    ap.add_argument("--prior_mode", default="auto", choices=["auto", "feedback", "chunk"])
    ap.add_argument("--skill_len", type=int, default=5); ap.add_argument("--dz", type=int, default=None)
    ap.add_argument("--nn_lambda", type=float, default=1.0); ap.add_argument("--icem_beta", type=float, default=2.0)
    ap.add_argument("--mppi_temp", type=float, default=0.1); ap.add_argument("--mppi_sigma", type=float, default=1.0)
    ap.add_argument("--n_pi", type=int, default=24); ap.add_argument("--pi_noise", type=float, default=0.3)
    ap.add_argument("--bon_n", type=int, default=300); ap.add_argument("--ret_m", type=int, default=256)
    ap.add_argument("--bc_kmax", type=int, default=100); ap.add_argument("--use_k", action="store_true")
    ap.add_argument("--vq_smooth", type=float, default=0.5); ap.add_argument("--vq_k", type=int, default=512)
    ap.add_argument("--alpha", type=float, default=3.0); ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--n_prop", type=int, default=64); ap.add_argument("--flow_kmax", type=int, default=25)
    ap.add_argument("--lp_qmax", type=int, default=5); ap.add_argument("--lp_m", type=int, default=1)
    ap.add_argument("--skimo_h", type=int, default=4)
    args = ap.parse_args()

    cfg = C.load_cfg(args.task); fs = cfg.plan_config.action_block
    offset, budget = args.offset, args.budget or 2 * args.offset
    name = args.name or auto_name(args)
    out_dir = C.results_dir() / args.task / f"{args.test}_off{offset}_b{budget}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_seeds = [-1] if args.method in TRAINING_FREE | RELEASED else C.parse_seeds(args.train_seeds)
    todo = [(ts, es) for ts in train_seeds for es in C.parse_seeds(args.seeds)
            if not (out_dir / f"ts{ts}_es{es}.json").exists()]
    if not todo:
        print(f"[skip] {out_dir} complete"); return
    dataset = C.load_dataset(cfg); process = C.fit_scalers(dataset, cfg)
    transform = {"pixels": C.img_transform(cfg.eval.img_size), "goal": C.img_transform(cfg.eval.img_size)}
    jepa = C.load_lewm(args.task)
    counter = BlockCounter(jepa)
    bank = C.load_bank(args.task)
    cache = {}
    nn = lambda: cache.setdefault("nn", BankNN(bank))
    segments = lambda: cache.setdefault("seg", BankSegments(bank, fs))
    pool = T.Pool(dataset, args.task) if args.test == "cross" else None
    callables = OmegaConf.to_container(cfg.eval.get("callables"), resolve=True)
    for ts, es in todo:
        out = out_dir / f"ts{ts}_es{es}.json"
        if out.exists():
            continue
        if args.test in ("standard", "perturb"):
            pairs = T.standard_pairs(dataset, es, offset, args.num_eval)
        elif args.test == "sage":
            pairs = T.sage_pairs(args.task, es, offset)
        elif args.test == "cross":
            pairs = T.cross_pairs(pool, dataset, es, offset, args.num_eval)
        else:
            pairs = T.load_pairs(args.task, args.test, es, offset)
        n = len(pairs["init_eps"])
        if n == 0:
            print(f"[skip] no pairs for seed {es}"); continue
        ctx = dict(jepa=jepa, bank=bank, fs=fs, task=args.task, train_seed=max(ts, 0), offset=offset, budget=budget,
                   seed=es, nn=nn, segments=segments)
        solver, hz, fb = build(args, ctx)
        diag = PlanDiag(solver, jepa, nn(), counter, planning=args.method in PLANNING)
        pc = dict(cfg.plan_config); pc.update(hz)
        policy = ICSPPolicy(solver=diag, config=swm.PlanConfig(**pc), process=process, transform=transform,
                            jepa=jepa, feedback_prior=fb)
        if args.test == "perturb":
            policy = T.PerturbPolicy(policy, args.task, max(1, offset // 4), max(2, offset // 2), es)
        cfg.eval.num_eval = n; cfg.world.max_episode_steps = 2 * budget
        world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(224, 224))
        world.set_policy(policy)
        counter.n = 0; t0 = time.time()
        video = (Path(args.video) / f"{args.task}_{args.test}_off{offset}_{name}_ts{ts}_es{es}") if args.video else None
        m = C.evaluate_pairs(world, dataset, pairs["init_eps"], pairs["init_steps"], pairs["goal_eps"],
                             pairs["goal_steps"], budget, callables, video)
        st = diag.stats()
        res = dict(task=args.task, test=args.test, method=args.method, name=name, offset=offset, budget=budget,
                   train_seed=ts, eval_seed=es, n=n, success_rate=float(m["success_rate"]),
                   episode_successes=np.asarray(m["episode_successes"]).astype(bool).tolist(),
                   success_step=np.asarray(m["success_step"]).tolist(),
                   pairs={k: np.asarray(v).tolist() for k, v in pairs.items() if k != "disp_range"},
                   time_s=time.time() - t0, config={k: getattr(args, k) for k in vars(args)},
                   group="C" if args.method in ("gcbc", "iql", "hiql") else ("A" if args.method in TRAINING_FREE else "B"),
                   n_iters=float(np.mean(getattr(solver, "n_iters", [0]) or [0])),
                   horizon_mean=float(np.mean(getattr(solver, "horizons", [0]) or [0])),
                   n_feedback=policy.n_feedback, perturb=getattr(policy, "log", None),
                   perturbed=([i in {p["env"] for p in policy.log} for i in range(n)] if args.test == "perturb" else None),
                   **st)
        json.dump(res, open(out, "w"))
        world.close()
        print(f"[eval] {args.task} {args.test} off={offset} b={budget} {name} ts={ts} es={es}: {res['success_rate']:.1f}% "
              f"blocks/replan={st['blocks_per_replan']:.0f} nn_plan={st['nn_plan']} ({res['time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
