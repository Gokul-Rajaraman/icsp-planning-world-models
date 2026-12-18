"""Shared setup: task table, eval-episode sampling, the frozen LeWM model and the long latent bank."""
import os
from pathlib import Path

import numpy as np
import torch
import stable_pretraining as spt
import stable_worldmodel as swm
from omegaconf import OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

ROOT = Path(__file__).resolve().parent.parent
TASKS = {
    "pusht":   dict(cfg="pusht",   ckpt="quentinll/lewm-pusht"),
    "cube":    dict(cfg="cube",    ckpt="quentinll/lewm-cube"),
    "tworoom": dict(cfg="tworoom", ckpt="quentinll/lewm-tworooms"),
    "reacher": dict(cfg="reacher", ckpt="quentinll/lewm-reacher"),
    "scene":   dict(cfg="scene",   ckpt="lewm-scene-swm/weights_epoch_10.pt"),   # trained here with LeWM's recipe (see tools/convert_lewm_ckpt.py)
}
OFFSETS = (25, 50, 100, 150, 200)       # every offset any test uses; their eval episodes never enter a bank
SCENE_OFFSETS = (25, 50, 100, 150, 200, 300)   # scene episodes are 501 steps long


def task_offsets(task):
    return SCENE_OFFSETS if task == "scene" else OFFSETS
EVAL_SEEDS = (47, 48, 49, 50, 51)


def banks_dir():
    d = Path(os.environ.get("ICSP_BANKS", ROOT / "banks"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir():
    d = Path(os.environ.get("ICSP_RESULTS", ROOT / "results"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_seeds(spec):
    """'42-51' -> [42, ..., 51]; '42,47' -> [42, 47]."""
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def load_cfg(task):
    return OmegaConf.load(ROOT / "configs/eval" / f"{TASKS[task]['cfg']}.yaml")


def load_dataset(cfg):
    return swm.data.HDF5Dataset(cfg.eval.dataset_name, keys_to_cache=list(cfg.dataset.keys_to_cache),
                                cache_dir=swm.data.utils.get_cache_dir())


def h5_path(cfg):
    return Path(swm.data.utils.get_cache_dir()) / "datasets" / f"{cfg.eval.dataset_name}.h5"


def fit_scalers(dataset, cfg):
    """Per-column StandardScalers, as in LeWM's evaluation (actions are planned in normalized units)."""
    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col == "pixels":
            continue
        sc = preprocessing.StandardScaler(); x = dataset.get_col_data(col); sc.fit(x[~np.isnan(x).any(axis=1)])
        process[col] = sc
        if col != "action":
            process[f"goal_{col}"] = sc
    return process


def img_transform(size=224):
    return transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                               transforms.Normalize(**spt.data.dataset_stats.ImageNet), transforms.Resize(size=size)])


def load_lewm(task):
    ckpt = os.environ.get(f"ICSP_CKPT_{task.upper()}", TASKS[task]["ckpt"])     # override for smoke tests
    jepa = swm.wm.utils.load_pretrained(ckpt).to("cuda").eval()
    jepa.requires_grad_(False); jepa.interpolate_pos_encoding = True
    return jepa


_COLS = {}
_PRIV = {}
SCENE_STATE = ["privileged_block_0_pos", "privileged_button_0_state", "privileged_button_1_state",
               "privileged_drawer_pos", "privileged_window_pos"]                # (x, y, z, b0, b1, drawer, window)


def scene_solved(a, b):
    """OGBench Scene's success test between object states a and b (cube 4 cm, buttons equal, drawer/window 4 cm)."""
    return ((np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) <= 0.04) & (a[..., 3] == b[..., 3])
            & (a[..., 4] == b[..., 4]) & (np.abs(a[..., 5] - b[..., 5]) <= 0.04) & (np.abs(a[..., 6] - b[..., 6]) <= 0.04))


def scene_state(dataset):
    if id(dataset) not in _PRIV:
        n = len(dataset.get_col_data("step_idx"))
        _PRIV[id(dataset)] = np.concatenate([np.asarray(dataset.get_col_data(c), dtype=np.float64).reshape(n, -1)
                                             for c in SCENE_STATE], axis=1)
    return _PRIV[id(dataset)]


def eval_episodes(dataset, seed, offset, num_eval):
    """Start states of the evaluation episodes for one seed (same sampling as LeWM's evaluation). Scene: only starts
    whose goal differs from the start in some object (play data often leaves every object in place for 50+ steps,
    and those goals are solved at t = 0); privileged state is used here only to construct the test."""
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    if id(dataset) not in _COLS:
        _COLS[id(dataset)] = (np.asarray(dataset.get_col_data(col)), np.asarray(dataset.get_col_data("step_idx")))
    ep_col, st_col = _COLS[id(dataset)]
    eps, inv = np.unique(ep_col, return_inverse=True)
    lens = np.zeros(len(eps), dtype=np.int64); np.maximum.at(lens, inv, st_col.astype(np.int64))
    max_start = (lens + 1 - offset - 1)[inv]
    ok = st_col <= max_start
    if "privileged_drawer_pos" in dataset.column_names:
        P = scene_state(dataset); j = np.minimum(np.arange(len(P)) + offset, len(P) - 1)
        ok &= ~scene_solved(P, P[j])
    valid = np.nonzero(ok)[0]
    g = np.random.default_rng(seed)
    idx = np.sort(valid[g.choice(len(valid) - 1, size=num_eval, replace=False)])
    rows = dataset.get_row_data(idx)
    return rows[col], rows["step_idx"]


def excluded_episodes(dataset, seeds=tuple(range(42, 52)), num_eval=50, offsets=OFFSETS):
    """Episodes used for evaluation by any of `seeds` at any offset. They never enter the training bank."""
    excl = set()
    for s in seeds:
        for off in offsets:
            try:
                e, _ = eval_episodes(dataset, s, off, num_eval); excl |= set(np.asarray(e).tolist())
            except Exception:
                pass
    return excl


def evaluate_pairs(world, dataset, init_eps, init_steps, goal_eps, goal_steps, budget, callables, video=None):
    """Like World.evaluate in dataset mode, but the start state and the goal may come from different episodes.

    Env i starts at (init_eps[i], init_steps[i]) and targets the dataset state at (goal_eps[i], goal_steps[i]).
    With goal_eps == init_eps and goal_steps == init_steps + offset this is exactly LeWM's protocol.
    """
    from collections import defaultdict
    from copy import deepcopy
    from stable_worldmodel.world.world import _apply_callables, save_panel_videos

    def rows(eps, steps):
        data = dataset.load_chunk(np.asarray(eps), np.asarray(steps), np.asarray(steps) + 1)
        out = {}
        for ep in data:
            for col in dataset.column_names:
                if col.startswith("goal"):
                    continue
                val = ep[col]
                if col.startswith("pixels"):
                    val = val.permute(0, 2, 3, 1)
                if not isinstance(val, (torch.Tensor, np.ndarray)):
                    continue
                arr = val.numpy() if isinstance(val, torch.Tensor) else val
                out.setdefault(col, []).append(arr[0])
        return {k: np.stack(v) for k, v in out.items()}

    n = len(init_eps)
    assert n == world.num_envs
    init_state = rows(init_eps, init_steps)
    goal_state = {("goal" if k == "pixels" else f"goal_{k}"): v for k, v in rows(goal_eps, goal_steps).items()}
    world.reset(seed=init_state.get("seed"))
    if callables:
        merged = {**init_state, **goal_state}
        for i in range(n):
            _apply_callables(world.envs.envs[i].unwrapped, callables, {k: v[i] for k, v in merged.items()})
    prefix = world.infos["pixels"].shape[:2]
    for src in (init_state, goal_state):
        for k, v in src.items():
            if k in world.infos or k in goal_state:
                world.infos[k] = np.broadcast_to(v[:, None, ...], prefix + v.shape[1:]).copy()
    snap = {k: world.infos[k].copy() for k in goal_state}
    succ = np.zeros(n, dtype=bool); first = np.full(n, -1)
    frames = defaultdict(list) if video else None
    t = [0]

    def on_step(w):
        w.infos.update(deepcopy(snap))
        new = w.terminateds & ~succ
        first[new] = t[0]; succ[:] |= w.terminateds; t[0] += 1
        if frames is not None:
            for i in range(w.num_envs):
                f = w.infos["pixels"][i]
                frames[i].append(np.asarray(f[-1] if f.ndim > 3 else f).copy())

    world._run(max_steps=budget, mode="wait", on_step=on_step)
    if frames:
        save_panel_videos(Path(video), {"agent": frames, "goal": goal_state["goal"]})
    return {"success_rate": 100.0 * succ.mean(), "episode_successes": succ, "success_step": first}


def load_bank(task):
    """Long latent bank written by scripts/build_bank.py: Z (N, D) fp16, ep, step, act (N, A) normalized."""
    p = banks_dir() / f"{task}_long.pt"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `python scripts/build_bank.py {task}` first")
    return torch.load(p)


def action_autocorr(bank):
    """Lag-1 autocorrelation of dataset actions within episodes. High for demonstrations, ~0 for random exploration."""
    a = bank["act"].float(); ep = bank["ep"]
    same = ep[1:] == ep[:-1]
    x, y = a[:-1][same], a[1:][same]
    x = (x - x.mean(0)) / (x.std(0) + 1e-8); y = (y - y.mean(0)) / (y.std(0) + 1e-8)
    return float((x * y).mean())
