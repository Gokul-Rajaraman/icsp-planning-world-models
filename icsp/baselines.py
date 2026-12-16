"""Goal-conditioned behaviour cloning (GCBC) on frozen LeWM latents, executed closed loop one block at a time.

This is the strongest baseline in our comparison. LeWM's own planner is stable_worldmodel's CEMSolver with LeWMCost.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class GCBC(nn.Module):
    def __init__(self, D, A, H=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * D, H), nn.GELU(), nn.Linear(H, H), nn.GELU(),
                                 nn.Linear(H, H), nn.GELU(), nn.Linear(H, A))

    def forward(self, z, g):
        return self.net(torch.cat([z, g, g - z], -1))


def train_gcbc(bank, fs, kmax=100, steps=6000, out=None, seed=0):
    Z = bank["Z"].float().cuda(); ep = bank["ep"].cuda(); st = bank["step"].cuda(); act = bank["act"].float().cuda()
    h = GCBC(Z.shape[1], act.shape[1] * fs).cuda()
    if out and Path(out).exists():
        h.load_state_dict(torch.load(out)); return h.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed)
    opt = torch.optim.AdamW(h.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(Z); offs = torch.arange(fs, device="cuda")
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(0, n - kmax - 1, (4096,), device="cuda", generator=g)
            k = torch.randint(fs, kmax + 1, (4096,), device="cuda", generator=g)
            j = i + k
            ok = (ep[j] == ep[i]) & (st[j] - st[i] == k) & (ep[i + fs - 1] == ep[i])
            i, j = i[ok], j[ok]
            a = act[i[:, None] + offs].reshape(len(i), -1)
            loss = ((h(Z[i], Z[j]) - a) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"[gcbc] final mse {loss.item():.4f}", flush=True)
    if out:
        tmp = f"{out}.tmp"; torch.save(h.state_dict(), tmp); Path(tmp).replace(out)
    return h.eval().requires_grad_(False)


class GCBCSolver:
    """Solver interface for stable_worldmodel: returns the GCBC action block for the current observation and goal."""
    def __init__(self, jepa, bc, horizon=1):
        self.jepa, self.bc, self._h = jepa, bc, horizon

    def configure(self, *, action_space, n_envs, config):
        self._n = n_envs; self._adim = int(np.prod(action_space.shape[1:]))

    horizon = property(lambda self: self._h)
    action_dim = property(lambda self: self._adim)
    n_envs = property(lambda self: self._n)

    def __call__(self, *a, **k):
        return self.solve(*a, **k)

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        J = self.jepa
        emb = J.encode({"pixels": info_dict["pixels"].cuda().float()})["emb"][:, -1:]
        zg = J.encode({"pixels": info_dict["goal"].cuda().float()})["emb"][:, -1]
        acts = []
        for _ in range(self._h):
            acts.append(self.bc(emb[:, -1], zg)); act = torch.stack(acts, 1)
            emb = torch.cat([emb, J.predict(emb[:, -3:], J.action_encoder(act)[:, -3:])[:, -1:]], 1)
        return {"actions": torch.stack(acts, 1).float().cpu()}


class LeWMCost(nn.Module):
    """LeWM's planning cost for stable_worldmodel's CEMSolver: squared latent distance between the last predicted
    embedding and the goal embedding."""
    def __init__(self, jepa, history_size=3):
        super().__init__()
        self.jepa, self.hs = jepa, history_size

    def get_cost(self, info, cand):
        J = self.jepa
        for k in list(info):
            if torch.is_tensor(info[k]):
                info[k] = info[k].to("cuda")
        goal = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v) and not k.startswith("hist_")}
        goal["pixels"] = goal["goal"]
        for k in list(goal):
            if k.startswith("goal_"):
                goal[k[5:]] = goal.pop(k)
        goal.pop("action", None)
        zg = J.encode(goal)["emb"][:, -1]                                         # (B, D)
        H = info["pixels"].size(2); B, S, T = cand.shape[:3]
        act_0, act_future = torch.split(cand, [H, T - H], dim=2)
        info["action"] = act_0
        init = J.encode({k: v[:, 0] for k, v in info.items() if torch.is_tensor(v) and not k.startswith("hist_")})
        emb = init["emb"].unsqueeze(1).expand(B, S, -1, -1).reshape(B * S, H, -1).clone()
        act = act_0.reshape(B * S, H, -1); act_future = act_future.reshape(B * S, T - H, -1)
        for t in range(T - H + 1):
            pred = J.predict(emb[:, -self.hs:], J.action_encoder(act)[:, -self.hs:])[:, -1:]
            emb = torch.cat([emb, pred], 1)
            if t < T - H:
                act = torch.cat([act, act_future[:, t:t + 1]], 1)
        return ((emb[:, -1].reshape(B, S, -1) - zg[:, None]) ** 2).sum(-1)
