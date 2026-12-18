"""Encode the task's training episodes with the frozen LeWM encoder into a long latent bank.

Episodes that any evaluation seed in --exclude_seeds uses (at every offset in common.task_offsets) are left out.

    python scripts/build_bank.py cube [--max_frames 600000] [--exclude_seeds 42-51] [--split SPLIT.json --split_key train]
--split keeps only the episodes listed under --split_key in a JSON split file (e.g. SAGE's released episode split, so that
SAGE's test queries are never in the bank); --max_frames 0 keeps every remaining frame.
writes $ICSP_BANKS/<task>_long.pt (default ./banks) with Z (N, D) fp16, ep (N,), step (N,), act (N, A) normalized.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, sys, time
from pathlib import Path

import h5py, numpy as np, torch
import stable_pretraining as spt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from icsp import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(C.TASKS))
    ap.add_argument("--max_frames", type=int, default=600000)
    ap.add_argument("--exclude_seeds", default="42-51")
    ap.add_argument("--split", default=None)
    ap.add_argument("--split_key", default="train")
    args = ap.parse_args()
    cfg = C.load_cfg(args.task); dataset = C.load_dataset(cfg)
    excl = C.excluded_episodes(dataset, C.parse_seeds(args.exclude_seeds), offsets=C.task_offsets(args.task))
    sc = C.fit_scalers(dataset, cfg)["action"]
    jepa = C.load_lewm(args.task)
    f = h5py.File(C.h5_path(cfg), "r")
    ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]; st = f["step_idx"][:]; N = len(ep)
    act = sc.transform(np.nan_to_num(f["action"][:].astype(np.float32))).astype(np.float32)
    CH = (f["pixels"].chunks[0] if f["pixels"].chunks else 100) * 20
    print(f"[bank] {args.task}: {N} frames, {len(np.unique(ep))} episodes, {len(excl)} held out", flush=True)
    MEAN = torch.tensor(spt.data.dataset_stats.ImageNet["mean"], device="cuda").view(1, 3, 1, 1)
    STD = torch.tensor(spt.data.dataset_stats.ImageNet["std"], device="cuda").view(1, 3, 1, 1)
    keep = ~np.isin(ep, list(excl))
    if args.split:
        import json
        sp = json.load(open(args.split)); allow = sp.get(args.split_key, sp.get(f"{args.split_key}_episode_idx"))
        keep &= np.isin(ep, np.asarray(allow))
        print(f"[bank] split {args.split}:{args.split_key}: {len(allow)} episodes allowed", flush=True)
    if args.max_frames <= 0:
        args.max_frames = int(keep.sum())
    Zs, idx, n, t0 = [], [], 0, time.time()
    with torch.inference_mode():
        for s0 in range(0, N, CH):
            s1 = min(s0 + CH, N); k = np.nonzero(keep[s0:s1])[0]
            if len(k) == 0:
                continue
            x = torch.from_numpy(f["pixels"][s0:s1][k]).cuda().permute(0, 3, 1, 2).float() / 255.0
            x = (x - MEAN) / STD
            if x.shape[-1] != 224:
                x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", antialias=True)
            Zs.append(torch.cat([jepa.encode({"pixels": x[j:j + 512].unsqueeze(1)})["emb"][:, 0]
                                 for j in range(0, len(x), 512)]).half().cpu())
            idx.append(s0 + k); n += len(k)
            if n >= args.max_frames:
                break
    idx = np.concatenate(idx)
    last = ep[idx[-1]]                                       # drop a trailing partial episode
    m = ep[idx] != last if (idx[-1] + 1 < N and ep[idx[-1] + 1] == last) else np.ones(len(idx), bool)
    out = dict(Z=torch.cat(Zs)[torch.from_numpy(m)], ep=torch.from_numpy(ep[idx][m].astype(np.int64)),
               step=torch.from_numpy(st[idx][m].astype(np.int64)), act=torch.from_numpy(act[idx][m]))
    dst = C.banks_dir() / f"{args.task}_long.pt"; torch.save(out, dst)
    print(f"[bank] kept {len(out['Z'])} frames in {time.time() - t0:.0f}s -> {dst}", flush=True)


if __name__ == "__main__":
    main()
