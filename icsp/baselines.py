"""Baselines on the same frozen LeWM latents and the same bank as ICSP.

  LeWMCost        LeWM's planning cost (terminal latent distance) for stable_worldmodel's CEMSolver.
  GCBC            goal-conditioned BC, optionally also conditioned on steps-to-go k; executed closed loop per block.
  PiMixCEM        TD-MPC-style: CEM with n_pi noisy GCBC plans injected into every iteration.
  BCWarmSolver    CEM warm-started from the GCBC plan rolled through the predictor.
  PriorSolver     the ICSP skill prior without the world model: mean code, or best of N codes by an IQL critic.
  RetrievalSolver nearest bank segment (start near the current state, future near the goal), replayed per block.
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import stable_worldmodel as swm
from stable_worldmodel.solver.utils import prepare_init_action

from .priors import LOGK_SCALE, goal_time_cond


def _save(state, out):
    tmp = f"{out}.{os.getpid()}.tmp"; torch.save(state, tmp); Path(tmp).replace(out)


class _SolverBase:
    """Minimal stable_worldmodel Solver interface for search-free policies."""
    def __init__(self, horizon=1):
        self._h = horizon

    def configure(self, *, action_space, n_envs, config):
        self._n = n_envs; self._adim = int(np.prod(action_space.shape[1:])) * config.action_block
        self._fs = config.action_block

    horizon = property(lambda self: self._h)
    action_dim = property(lambda self: self._adim)
    n_envs = property(lambda self: self._n)

    def __call__(self, *a, **k):
        return self.solve(*a, **k)


def encode_pair(J, info_dict):
    z0 = J.encode({"pixels": info_dict["pixels"].cuda().float()})["emb"][:, -1]
    zg = J.encode({"pixels": info_dict["goal"].cuda().float()})["emb"][:, -1]
    return z0, zg


# ---- LeWM cost --------------------------------------------------------------------------------------------------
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
        zg = J.encode(goal)["emb"][:, -1]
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


# ---- GCBC -------------------------------------------------------------------------------------------------------
class GCBC(nn.Module):
    def __init__(self, D, A, H=1024, use_k=False):
        super().__init__()
        self.use_k = use_k
        self.net = nn.Sequential(nn.Linear(3 * D + int(use_k), H), nn.GELU(), nn.Linear(H, H), nn.GELU(),
                                 nn.Linear(H, H), nn.GELU(), nn.Linear(H, A))

    def forward(self, z, g, k=None):
        x = [z, g, g - z]
        if self.use_k:
            x.append((torch.log1p(k.float().clamp(min=0)) / LOGK_SCALE)[:, None].to(z.dtype))
        return self.net(torch.cat(x, -1))


def train_gcbc(bank, fs, kmax=100, steps=6000, out=None, seed=0, use_k=False):
    Z = bank["Z"].float().cuda(); ep = bank["ep"].cuda(); st = bank["step"].cuda(); act = bank["act"].float().cuda()
    h = GCBC(Z.shape[1], act.shape[1] * fs, use_k=use_k).cuda()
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
            i, j, k = i[ok], j[ok], k[ok]
            a = act[i[:, None] + offs].reshape(len(i), -1)
            loss = ((h(Z[i], Z[j], k) - a) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"[gcbc{'_k' if use_k else ''}] final mse {loss.item():.4f}", flush=True)
    if out:
        _save(h.state_dict(), out)
    return h.eval().requires_grad_(False)


class GCBCSolver(_SolverBase):
    """Executes GCBC one block at a time (horizon 1). With a k-conditioned GCBC, k = offset - elapsed time."""
    def __init__(self, jepa, bc, horizon=1, offset=None):
        super().__init__(horizon); self.jepa, self.bc, self.offset = jepa, bc, offset

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        J = self.jepa; z0, zg = encode_pair(J, info_dict)
        k = None
        if self.bc.use_k:
            t = info_dict["hist_t"].cuda().float() if "hist_t" in info_dict else torch.zeros(len(z0), device="cuda")
            k = (self.offset - t).clamp(min=self._fs)
        emb = z0[:, None]; acts = []
        for _ in range(self._h):
            acts.append(self.bc(emb[:, -1], zg, k)); act = torch.stack(acts, 1)
            emb = torch.cat([emb, J.predict(emb[:, -3:], J.action_encoder(act)[:, -3:])[:, -1:]], 1)
            if k is not None:
                k = (k - self._fs).clamp(min=self._fs)
        return {"actions": torch.stack(acts, 1).float().cpu()}


def bc_plan(J, bc, z0, zg, H, noise=0.0, n=1, k0=None, fs=5):
    """n GCBC plans per env (the first noiseless), rolled through the predictor: (B, n, H, A). k0: steps-to-go per env
    for a k-conditioned GCBC (decreases by fs per block)."""
    B = z0.shape[0]
    emb = z0[:, None].repeat_interleave(n, 0); g = zg.repeat_interleave(n, 0); acts = []
    k = None if k0 is None else k0.repeat_interleave(n, 0).float()
    for _ in range(H):
        a = bc(emb[:, -1], g, None if k is None else k.clamp(min=fs))
        if k is not None:
            k = k - fs
        if noise > 0:
            a = a + noise * torch.randn_like(a) * (torch.arange(len(a), device=a.device) % n != 0)[:, None]
        acts.append(a)
        act = torch.stack(acts, 1)
        emb = torch.cat([emb, J.predict(emb[:, -3:], J.action_encoder(act)[:, -3:])[:, -1:]], 1)
    return torch.stack(acts, 1).reshape(B, n, H, -1)


def _bc_k0(bc, info_dict, offset, n):
    if not bc.use_k:
        return None
    t = info_dict["hist_t"].cuda().float() if "hist_t" in info_dict else torch.zeros(n, device="cuda")
    return offset - t


class PiMixCEM(swm.solver.CEMSolver):
    """GCBC-seeded CEM (TD-MPC-style policy prior): n_pi noisy GCBC plans replace Gaussian samples in every CEM
    iteration."""
    def __init__(self, *a, jepa=None, bc=None, n_pi=24, pi_noise=0.3, offset=None, **k):
        super().__init__(*a, **k); self.J, self.bc, self.n_pi, self.pi_noise, self.offset = jepa, bc, n_pi, pi_noise, offset

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        z0, zg = encode_pair(self.J, info_dict)
        k0 = _bc_k0(self.bc, info_dict, self.offset, len(z0))
        pool = bc_plan(self.J, self.bc, z0, zg, self.horizon, self.pi_noise, self.n_pi, k0,
                       self._config.action_block).to(self.dtype)
        total = len(next(iter(info_dict.values())))
        init_action = prepare_init_action(self.model, info_dict, init_action, self.horizon, n_envs=total,
                                          action_dim=self.action_dim)
        mean, var = self.init_action_distrib(total, init_action)
        mean, var = mean.to(self.device), var.to(self.device)
        for s0 in range(0, total, self.batch_size):
            s1 = min(s0 + self.batch_size, total); bs = s1 - s0
            bm, bv = mean[s0:s1], var[s0:s1]
            ex = {}
            for kk, v in info_dict.items():
                vb = v[s0:s1]
                if torch.is_tensor(v):
                    vb = vb.to(device=self.device, dtype=self.dtype if vb.is_floating_point() else None).unsqueeze(1).expand(bs, self.num_samples, *vb.shape[1:])
                elif isinstance(v, np.ndarray):
                    vb = np.repeat(vb[:, None, ...], self.num_samples, axis=1)
                ex[kk] = vb
            for _ in range(self.n_steps):
                cand = torch.randn(bs, self.num_samples, self.horizon, self.action_dim, generator=self.torch_gen,
                                   device=self.device, dtype=self.dtype) * bv.unsqueeze(1) + bm.unsqueeze(1)
                cand[:, 0] = bm
                cand[:, 1:1 + self.n_pi] = pool[s0:s1]
                c = self.model.get_cost(ex, cand)
                ti = torch.topk(c, k=self.topk, dim=1, largest=False).indices
                top = cand[torch.arange(bs, device=self.device)[:, None], ti]
                bm, bv = top.mean(1), top.std(1)
            mean[s0:s1], var[s0:s1] = bm, bv
        return {"costs": [0.0] * total, "actions": mean.detach().cpu(), "mean": [mean.detach().cpu()], "var": [var.detach().cpu()]}


class BCWarmSolver:
    """GCBC-warm CEM: the initial mean is the GCBC plan rolled out through the frozen predictor."""
    def __init__(self, base, jepa, bc, offset=None):
        self.base, self.jepa, self.bc, self.offset = base, jepa, bc, offset

    def configure(self, **kw):
        self.base.configure(**kw)

    action_dim = property(lambda self: self.base.action_dim)
    n_envs = property(lambda self: self.base.n_envs)
    horizon = property(lambda self: self.base.horizon)

    def __call__(self, *a, **k):
        return self.solve(*a, **k)

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        z0, zg = encode_pair(self.jepa, info_dict)
        k0 = _bc_k0(self.bc, info_dict, self.offset, len(z0))
        plan = bc_plan(self.jepa, self.bc, z0, zg, self.base.horizon, k0=k0,
                       fs=self.base._config.action_block)[:, 0].cpu()
        return self.base.solve(info_dict, init_action=plan)


# ---- prior without search ---------------------------------------------------------------------------------------
class PriorSolver(_SolverBase):
    """Executes the ICSP skill prior without the world model, with the same inputs as ICSP (goal, and steps-to-go when
    the prior uses k). mode 'mean': the zero (mean) code. mode 'bon': N codes from N(0, I), each scored by the prior's
    own likelihood of its decoded chunk (negative CVAE free energy: reconstruction error of the chunk re-encoded and
    re-decoded, plus beta * KL of its posterior), with no world model; the best is executed. With a feedback prior the
    policy re-decodes each block from the real observation."""
    def __init__(self, jepa, prior, offset, mode="mean", n=300, beta=0.03, seed=0, Hc=5):
        super().__init__(Hc); self.jepa, self.prior, self.offset, self.mode, self.n, self.beta = jepa, prior, offset, mode, n, beta
        self.gen = torch.Generator(device="cuda").manual_seed(seed)

    def _decode_open(self, z0, u, cv):
        pr = self.prior
        if pr.feedback:                                     # without a world model, blocks are decoded from z0
            return torch.cat([pr.decode_block(z0, u, cv, j) for j in range(pr.Hc)], -1)
        return pr.decode(z0, u, cv)

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        J, pr = self.jepa, self.prior; z0, zg = encode_pair(J, info_dict); B = len(z0); Hc = self._h
        t = info_dict["hist_t"].cuda().float() if "hist_t" in info_dict else torch.zeros(B, device="cuda")
        if pr.cond == 0:
            cv = None
        elif getattr(pr, "use_k", True):
            cv = goal_time_cond(zg, (self.offset - t).clamp(min=Hc * self._fs))
        else:
            cv = zg
        if self.mode == "mean":
            u = torch.zeros(B, pr.dz, device="cuda")
        else:
            N = self.n
            uu = torch.randn(B * N, pr.dz, device="cuda", generator=self.gen)
            zr = z0.repeat_interleave(N, 0); cr = None if cv is None else cv.repeat_interleave(N, 0)
            plan = self._decode_open(zr, uu, cr)
            mu, lv = pr.encode(zr, plan, cr)
            rec = ((self._decode_open(zr, mu, cr) - plan) ** 2).sum(-1) / (self.action_dim // self._fs)
            kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)
            score = -(rec + self.beta * kl)
            u = uu.reshape(B, N, -1)[torch.arange(B, device="cuda"), score.reshape(B, N).argmax(1)]
        plan = self._decode_open(z0, u, cv).reshape(B, Hc, -1)
        skill = {"u": u.float().cpu(), "cv": None if cv is None else cv.float().cpu(),
                 "n": torch.full((B,), Hc, dtype=torch.long)} if pr.feedback else None
        return {"actions": plan.float().cpu(), "skill": skill}


# ---- retrieval --------------------------------------------------------------------------------------------------
class RetrievalSolver(_SolverBase):
    """Finds the bank segment (i, j) minimising ||z_i - z_t||^2 + ||z_j - z_goal||^2 over the M bank frames nearest the
    current latent and their futures j in (i, i + W] within the same episode, then executes the next block of its
    recorded actions. Replans every block (closed-loop replay)."""
    def __init__(self, bank, fs, M=256, W=200):
        super().__init__(1)
        self.Z = bank["Z"].float().cuda(); self.ep = bank["ep"].cuda(); self.act = bank["act"].float().cuda()
        self.Zsq = (self.Z ** 2).sum(1); self.M, self.W, self.fs_ = M, W, fs
        self.jepa = None

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        z0, zg = encode_pair(self.jepa, info_dict); B = len(z0); N = len(self.Z); fs = self.fs_
        out = torch.zeros(B, 1, self.action_dim)
        for b in range(B):
            d0 = self.Zsq - 2 * self.Z @ z0[b] + (z0[b] ** 2).sum()
            d0[N - fs:] = float("inf")
            cand = torch.topk(d0, self.M, largest=False).indices                    # (M,)
            off = torch.arange(fs, self.W + 1, device="cuda")
            j = (cand[:, None] + off[None]).clamp(max=N - 1)                        # (M, W')
            same = self.ep[j] == self.ep[cand][:, None]
            dg = ((self.Z[j] - zg[b]) ** 2).sum(-1).masked_fill(~same, float("inf"))
            tot = d0[cand][:, None] + dg
            m, w = divmod(int(tot.argmin()), tot.shape[1])
            i = int(cand[m])
            out[b, 0] = self.act[i:i + fs].reshape(-1).cpu()
        return {"actions": out}
