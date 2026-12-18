"""Evaluation tests: start/goal pairs and mid-episode perturbations.

  standard  LeWM's protocol: start (ep, s), goal (ep, s + offset), 50 episodes per eval seed.
  cross     start as in 'standard'; goal = a state of a different held-out episode whose privileged displacement from
            the start lies inside the 10-90% range of within-episode displacements at this offset, and which passes
            the reachability filter (Cube, Scene: the goal cube rests on the table; other tasks: every dataset state is a
            valid resting configuration).
  sage      SAGE's released query manifests (exact paper draws; seeds 32, 42, 52).
  stitch    'cross' pairs that no single bank episode connects within the budget but a latent graph over bank
            segments does (two or more episodes needed). Built by scripts/make_pairs.py.
  perturb   'standard' pairs; at a random step in [offset/4, offset/2] the cube (Cube, Scene: 3-6 cm in xy) or the T block
            (20-40 px and up to 30 degrees) is displaced.

Privileged state is only used here, to construct and filter tests; no method sees it.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import common as C

PRIV = {"cube": "privileged_block_0_pos", "pusht": "state", "tworoom": "proprio", "reacher": "qpos",
        "scene": C.SCENE_STATE}                                     # scene: (x, y, z, b0, b1, drawer, window)


def displacement(task, a, b):
    if task == "pusht":
        dp = np.linalg.norm(a[..., 2:4] - b[..., 2:4], axis=-1)
        da = np.abs(a[..., 4] - b[..., 4]); da = np.minimum(da, 2 * np.pi - da)
        return dp + 50.0 * da                                   # 20 px ~ 0.4 rad (the success thresholds' ratio)
    if task == "tworoom":
        return np.linalg.norm(a[..., :2] - b[..., :2], axis=-1)
    if task == "scene":                                         # metres; a button toggle counts as 5 cm
        return (np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) + np.abs(a[..., 5] - b[..., 5])
                + np.abs(a[..., 6] - b[..., 6]) + 0.05 * (np.abs(a[..., 3] - b[..., 3]) + np.abs(a[..., 4] - b[..., 4])))
    return np.linalg.norm(a - b, axis=-1)


class Pool:
    """Held-out episodes and per-row privileged state, for building tests."""
    def __init__(self, dataset, task, num_eval=50):
        col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
        self.ep = np.asarray(dataset.get_col_data(col)); self.st = np.asarray(dataset.get_col_data("step_idx"))
        cols = PRIV[task] if isinstance(PRIV[task], list) else [PRIV[task]]
        self.priv = np.concatenate([np.asarray(dataset.get_col_data(c), dtype=np.float64).reshape(len(self.ep), -1)
                                    for c in cols], axis=1)
        self.task, self.dataset, self.num_eval = task, dataset, num_eval
        self.held = np.array(sorted(C.excluded_episodes(dataset, offsets=C.task_offsets(task))))
        self.row = {}
        starts = np.r_[0, np.nonzero(np.diff(self.ep))[0] + 1]
        for s0 in starts:
            self.row[int(self.ep[s0])] = int(s0)
        if task in ("cube", "scene"):
            self.rest_z = np.percentile(self.priv[:, 2], 5)

    def state(self, ep, step):
        return self.priv[self.row[int(ep)] + int(step)]

    def ep_len(self, ep):
        r = self.row[int(ep)]; e = self.ep[r]
        n = r
        while n < len(self.ep) and self.ep[n] == e:
            n += 1
        return n - r

    def valid_goal(self, s):
        if self.task in ("cube", "scene"):
            return abs(s[2] - self.rest_z) < 0.01
        return True


def standard_pairs(dataset, seed, offset, num_eval=50):
    eps, starts = C.eval_episodes(dataset, seed, offset, num_eval)
    eps, starts = np.asarray(eps), np.asarray(starts)
    return dict(init_eps=eps, init_steps=starts, goal_eps=eps, goal_steps=starts + offset)


def cross_pairs(pool, dataset, seed, offset, num_eval=50, max_tries=200, n_starts=None):
    """Cross-episode goals with displacement matched to within-episode goals at this offset. Starts are the seed's
    standard starts, or (n_starts given) random states of held-out episodes."""
    sp = standard_pairs(dataset, seed, offset, num_eval)
    d_in = np.array([displacement(pool.task, pool.state(e, s), pool.state(e, s + offset))
                     for e, s in zip(sp["init_eps"], sp["init_steps"])])
    lo, hi = np.percentile(d_in, [10, 90])
    g = np.random.default_rng(1000 + seed)
    if n_starts:
        ee = g.choice(pool.held, n_starts)
        sp = dict(init_eps=ee, init_steps=np.array([int(g.integers(0, pool.ep_len(e))) for e in ee]))
    ge, gs = [], []
    for e, s in zip(sp["init_eps"], sp["init_steps"]):
        s0 = pool.state(e, s)
        for _ in range(max_tries):
            e2 = int(g.choice(pool.held))
            if e2 == e:
                continue
            t2 = int(g.integers(0, pool.ep_len(e2)))
            s2 = pool.state(e2, t2)
            if pool.task == "scene" and C.scene_solved(s0, s2):             # already solved at t = 0
                continue
            if pool.valid_goal(s2) and lo <= displacement(pool.task, s0, s2) <= hi:
                ge.append(e2); gs.append(t2); break
        else:
            ge.append(-1); gs.append(-1)
    ok = np.array(ge) >= 0
    return dict(init_eps=sp["init_eps"][ok], init_steps=sp["init_steps"][ok], goal_eps=np.array(ge)[ok],
                goal_steps=np.array(gs)[ok], disp_range=[float(lo), float(hi)])


SAGE_MANIFESTS = Path(os.environ.get("ICSP_SAGE_MANIFESTS", Path(os.environ.get("ICSP_EXT", Path(__file__).resolve().parent.parent / "ext")) / "SAGE/data/manifests"))


def sage_pairs(task, seed, offset):
    """SAGE's released evaluation queries (data/manifests/<task>/seed<seed>/h<offset>.json in github.com/PKU-ML/SAGE):
    the exact episode, start frame and goal frame of every query in their paper tables (seeds 32, 42, 52)."""
    m = json.load(open(SAGE_MANIFESTS / task / f"seed{seed}" / f"h{offset}.json"))
    if "records" in m:
        e = np.array([r["episode_id"] for r in m["records"]]); s = np.array([r["start_frame"] for r in m["records"]])
        g = np.array([r["goal_frame"] for r in m["records"]])
    else:
        e = np.asarray(m["episodes_idx"]); s = np.asarray(m["start_steps"]); g = s + int(m["goal_offset_steps"])
    assert (g - s == offset).all()
    o = np.lexsort((s, e))
    return dict(init_eps=e[o], init_steps=s[o], goal_eps=e[o], goal_steps=g[o])


def load_pairs(task, test, seed, offset):
    p = Path(C.results_dir()) / "pairs" / f"{task}_{test}_off{offset}_seed{seed}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p}: run scripts/make_pairs.py {task} first")
    d = json.load(open(p))
    return {k: np.asarray(d[k]) for k in ("init_eps", "init_steps", "goal_eps", "goal_steps")}


class PerturbPolicy:
    """Wraps a policy; displaces the object once per env at a random step in [lo, hi)."""
    def __init__(self, base, task, lo, hi, seed):
        self.base, self.task = base, task
        self.g = np.random.default_rng(2000 + seed); self.lo, self.hi = lo, hi
        self.t = 0; self.when = None; self.done = None; self.log = []

    def __getattr__(self, k):
        return getattr(self.__dict__["base"], k)

    def set_env(self, env):
        self.base.set_env(env)
        n = env.num_envs
        self.when = self.g.integers(self.lo, max(self.lo + 1, self.hi), size=n); self.done = np.zeros(n, bool)

    def _perturb(self, env_i):
        u = self.base.env.envs[env_i].unwrapped
        ang = self.g.uniform(0, 2 * np.pi)
        if self.task in ("cube", "scene"):
            import mujoco
            r = self.g.uniform(0.03, 0.06)
            j = u._data.joint("object_joint_0")
            j.qpos[0] = j.qpos[0] + r * np.cos(ang); j.qpos[1] = j.qpos[1] + r * np.sin(ang); j.qvel[:] = 0
            mujoco.mj_forward(u._model, u._data)
            self.log.append(dict(env=int(env_i), t=int(self.t), shift=float(r)))
        elif self.task == "pusht":
            r = self.g.uniform(20, 40); rot = self.g.uniform(-np.pi / 6, np.pi / 6)
            x, y = u.block.position
            u.block.position = (float(np.clip(x + r * np.cos(ang), 60, 450)), float(np.clip(y + r * np.sin(ang), 60, 450)))
            u.block.angle = u.block.angle + rot; u.block.velocity = (0.0, 0.0)
            self.log.append(dict(env=int(env_i), t=int(self.t), shift=float(r), rot=float(rot)))

    def get_action(self, info_dict, **kw):
        term = info_dict.get("terminated")
        n = len(self.when)                                          # infos carry a history axis: (n, 1)
        dead = np.asarray(term, dtype=bool).reshape(n, -1)[:, -1] if term is not None else np.zeros(n, bool)
        for i in np.nonzero((self.when == self.t) & ~self.done & ~dead)[0]:
            self._perturb(i); self.done[i] = True
        self.t += 1
        return self.base.get_action(info_dict, **kw)
