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
}
OFFSETS = (25, 50, 100)


def banks_dir():
    d = Path(os.environ.get("ICSP_BANKS", ROOT / "banks"))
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
    jepa = swm.wm.utils.load_pretrained(TASKS[task]["ckpt"]).to("cuda").eval()
    jepa.requires_grad_(False); jepa.interpolate_pos_encoding = True
    return jepa


_COLS = {}


def eval_episodes(dataset, seed, offset, num_eval):
    """Start states of the evaluation episodes for one seed (same sampling as LeWM's evaluation)."""
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    if id(dataset) not in _COLS:
        _COLS[id(dataset)] = (np.asarray(dataset.get_col_data(col)), np.asarray(dataset.get_col_data("step_idx")))
    ep_col, st_col = _COLS[id(dataset)]
    eps, inv = np.unique(ep_col, return_inverse=True)
    lens = np.zeros(len(eps), dtype=np.int64); np.maximum.at(lens, inv, st_col.astype(np.int64))
    max_start = (lens + 1 - offset - 1)[inv]
    valid = np.nonzero(st_col <= max_start)[0]
    g = np.random.default_rng(seed)
    idx = np.sort(valid[g.choice(len(valid) - 1, size=num_eval, replace=False)])
    rows = dataset.get_row_data(idx)
    return rows[col], rows["step_idx"]


def excluded_episodes(dataset, seeds, num_eval=50):
    """Episodes used for evaluation by any of `seeds` at any offset. They never enter the training bank."""
    excl = set()
    for s in seeds:
        for off in OFFSETS:
            try:
                e, _ = eval_episodes(dataset, s, off, num_eval); excl |= set(np.asarray(e).tolist())
            except Exception:
                pass
    return excl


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
