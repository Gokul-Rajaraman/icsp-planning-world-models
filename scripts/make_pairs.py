"""Build stitching test pairs: start/goal pairs that no single bank episode connects within the budget, but that a
latent graph over bank segments connects by combining two or more episodes.

    python scripts/make_pairs.py cube --offsets 50 100 --seeds 47-51

Graph: nodes are bank frames at block boundaries (every fs steps). Edges join consecutive blocks of an episode and,
across episodes, each node to its 8 nearest nodes whose squared latent distance is below tau, the median distance of
one block of motion. A start (goal) touches the nodes within tau of its latent. A pair is single-episode reachable if
some episode passes a start node and later (within the budget) a goal node; it is stitch-reachable if the graph
connects them within budget / fs hops. Stitch pairs are the second kind but not the first. Candidates are the
cross-episode pairs of icsp/tests.py (held-out episodes, displacement matched to the offset).
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from icsp import common as C
from icsp import tests as T


def encode_rows(jepa, dataset, eps, steps, tf):
    data = dataset.load_chunk(np.asarray(eps), np.asarray(steps), np.asarray(steps) + 1)
    px = torch.stack([tf(ep["pixels"][0].permute(1, 2, 0).numpy()) for ep in data]).cuda()
    with torch.inference_mode():
        return torch.cat([jepa.encode({"pixels": px[i:i + 256, None]})["emb"][:, 0] for i in range(0, len(px), 256)]).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("--offsets", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--seeds", default="47-51"); ap.add_argument("--n_cand", type=int, default=600)
    ap.add_argument("--n_keep", type=int, default=50)
    args = ap.parse_args()
    cfg = C.load_cfg(args.task); fs = cfg.plan_config.action_block
    dataset = C.load_dataset(cfg); bank = C.load_bank(args.task); jepa = C.load_lewm(args.task)
    pool = T.Pool(dataset, args.task); tf = C.img_transform(cfg.eval.img_size)
    # ---- graph over bank blocks ----
    ep = bank["ep"].numpy(); st = bank["step"].numpy()
    nodes = np.nonzero(st % fs == 0)[0]
    Zn = bank["Z"][nodes].float().cuda(); N = len(nodes)
    nxt = np.nonzero((ep[nodes][1:] == ep[nodes][:-1]) & (st[nodes][1:] - st[nodes][:-1] == fs))[0]
    tau = float(((Zn[nxt + 1] - Zn[nxt]) ** 2).sum(1).median())
    sq = (Zn ** 2).sum(1); rows, cols = [nxt], [nxt + 1]
    for s in range(0, N, 4096):
        d = sq[s:s + 4096, None] - 2 * Zn[s:s + 4096] @ Zn.T + sq[None]
        v, j = torch.topk(d, 9, dim=1, largest=False)
        ok = (v < tau) & (j != torch.arange(s, min(s + 4096, N), device="cuda")[:, None])
        r = torch.arange(s, min(s + 4096, N), device="cuda")[:, None].expand_as(j)[ok]
        rows.append(r.cpu().numpy()); cols.append(j[ok].cpu().numpy())
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    cross = ep[nodes][rows] != ep[nodes][cols]
    G = csr_matrix((np.ones(len(rows) + cross.sum()), (np.r_[rows, cols[cross]], np.r_[cols, rows[cross]])), shape=(N, N))
    print(f"[graph] {N} nodes, tau {tau:.2f}, temporal {len(nxt)}, cross-episode {int(cross.sum())} edges", flush=True)
    out_dir = C.results_dir() / "pairs"; out_dir.mkdir(parents=True, exist_ok=True)

    def near(z):
        d = sq[None] - 2 * z @ Zn.T + (z ** 2).sum(1, keepdim=True)
        v, j = torch.topk(d, 32, dim=1, largest=False)
        return [jj[vv < tau].cpu().numpy() for vv, jj in zip(v, j)]

    for off in args.offsets:
        budget = 2 * off
        for seed in C.parse_seeds(args.seeds):
            cp = T.cross_pairs(pool, dataset, seed, off, 50, n_starts=args.n_cand)
            cand = {k: list(cp[k]) for k in ("init_eps", "init_steps", "goal_eps", "goal_steps")}
            zs = encode_rows(jepa, dataset, cand["init_eps"], cand["init_steps"], tf)
            zg = encode_rows(jepa, dataset, cand["goal_eps"], cand["goal_steps"], tf)
            S, Gs = near(zs), near(zg)
            keep, stats = [], dict(n=len(zs), no_touch=0, single=0, stitch=0, unreachable=0)
            for i in range(len(zs)):
                if len(S[i]) == 0 or len(Gs[i]) == 0:
                    stats["no_touch"] += 1; continue
                a, g = nodes[S[i]], nodes[Gs[i]]
                same = (ep[a][:, None] == ep[g][None]) & (st[g][None] - st[a][:, None] > 0) & (st[g][None] - st[a][:, None] <= budget)
                if same.any():
                    stats["single"] += 1; continue
                dist = dijkstra(G, directed=True, indices=S[i], unweighted=True, limit=budget // fs, min_only=True)
                if np.isfinite(dist[Gs[i]]).any():
                    stats["stitch"] += 1; keep.append(i)
                else:
                    stats["unreachable"] += 1
            keep = keep[:args.n_keep]
            pairs = {k: [int(cand[k][i]) for i in keep] for k in cand}
            json.dump(dict(pairs, stats=stats, tau=tau), open(out_dir / f"{args.task}_stitch_off{off}_seed{seed}.json", "w"))
            print(f"[pairs] {args.task} off={off} seed={seed}: {stats} -> kept {len(keep)}", flush=True)


if __name__ == "__main__":
    main()
