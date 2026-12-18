"""Re-implementations of four recent planners that, like ICSP, add learned components on top of a frozen LeWM. Every
component trains on the same bank (eval episodes excluded) and on frozen LeWM latents; no method changes LeWM.

  SAGE       subgoal generator G(z_t, z_g, D, tau) -> z_{t+tau} plus an 8-mode GMM option prior over tau-step action
             chunks; 300 candidates (top mean + mixture samples), 30 CEM rounds scored by LeWM's terminal distance to
             the generated subgoal, elite mean executed open loop for tau steps (arXiv 2607.17973).
  LeFlow     rectified-flow generator of the interior of a 5-block latent path with clamped endpoints (z_0, z_goal),
             an inverse-dynamics decoder and a consistency loss through the frozen predictor; N proposals reranked by
             LeWM rollout distance to the goal, best executed (arXiv 2608.24855).
  LePlanner  plan tokens refined K times by a learned refiner that reads the frozen-LeWM rollout of its own plan,
             trained through the predictor with the arrival-and-hold objective, deep supervision and a behaviour-
             density support penalty (arXiv 2609.13845).
  SkiMo      SPiRL-style skill prior plus a learned skill-level dynamics model z_{t+25} = D(z_t, u); CEM over skill
             chains scored by D alone (arXiv 2207.07560). This one trains a dynamics model (its defining feature),
             which the benchmark's fairness rule otherwise forbids.

Deviations from the papers (recorded in the write-up): MLP networks replace SAGE's and LeFlow's Transformers (same
inputs and losses); conditioning uses the current latent only (all our planners replan from the last frame); action
bounds for LePlanner come from the bank's normalised action range.
"""
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import _SolverBase, encode_pair

SCALE = float(os.environ.get("ICSP_STEPS_SCALE", 1.0))             # smoke tests only: shrinks every training run
DSET = [15, 20, 25, 30, 40, 45, 50, 60, 65, 75, 90, 100, 115, 125, 140, 150, 175, 200]   # SAGE offsets (+175, 200)
TAUS = [15, 20, 25]


def _save(state, out):
    tmp = f"{out}.{os.getpid()}.tmp"; torch.save(state, tmp); Path(tmp).replace(out)


def _mlp(i, o, h=1024, n=3, ln=False):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if ln else []) + [nn.GELU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def roll(J, z0, acts, hist=3):
    """Frozen-LeWM rollout from a single latent: z0 (B, D), acts (B, H, A) -> predicted latents (B, H, D)."""
    e = z0[:, None]
    for h in range(acts.shape[1]):
        ae = J.action_encoder(acts[:, :h + 1])
        e = torch.cat([e, J.predict(e[:, -hist:], ae[:, -hist:])[:, -1:]], 1)
    return e[:, 1:]


def _pairs(bank, n, kmin, kmax, gen, extra=0):
    """Random (i, j = i + k) index pairs inside one episode, contiguous; also requires i + extra in the episode."""
    ep, st = bank["ep"].cuda(), bank["step"].cuda(); N = len(ep)
    i = torch.randint(0, N - max(kmax, extra) - 1, (n,), device="cuda", generator=gen)
    k = torch.randint(kmin, kmax + 1, (n,), device="cuda", generator=gen)
    j = i + k; e2 = i + max(extra, 0)
    ok = (ep[j] == ep[i]) & (st[j] - st[i] == k) & (ep[e2] == ep[i]) & (st[e2] - st[i] == max(extra, 0))
    return i[ok], j[ok], k[ok]


# ==== SAGE ======================================================================================================
class SAGE(nn.Module):
    def __init__(self, D, Ab, nbmax=5, M=8, h=1024):
        super().__init__()
        self.D, self.Ab, self.nbmax, self.M = D, Ab, nbmax, M
        P = nbmax * Ab
        self.G = _mlp(2 * D + 2, D, h)                                       # residual on the far-goal latent
        self.q = _mlp(3 * D + 2, M * (2 * P + 1), h)

    @staticmethod
    def _t(delta, tau):
        return torch.stack([delta.float() / 200.0, tau.float() / 25.0], -1)

    def subgoal(self, z, zg, delta, tau):
        return zg + self.G(torch.cat([z, zg, self._t(delta, tau)], -1))

    def mixture(self, z, zg, delta, tau, zs):
        out = self.q(torch.cat([z, zg, self._t(delta, tau), zs], -1))
        M, P = self.M, self.nbmax * self.Ab
        logits = out[:, :M]
        mu, ls = out[:, M:].reshape(-1, M, 2, P).unbind(2)
        return logits, mu, ls.clamp(-5, 1)


def train_sage(bank, fs, seed=0, steps=8000, out=None):
    steps = max(10, int(steps * SCALE))
    Z = bank["Z"].float().cuda(); act = bank["act"].float().cuda(); D = Z.shape[1]; Ab = act.shape[1] * fs
    m = SAGE(D, Ab).cuda()
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed)
    dset = torch.tensor(DSET, device="cuda"); taus = torch.tensor(TAUS, device="cuda")
    P = 5 * Ab; offs = torch.arange(25, device="cuda")

    def batch(n=4096):
        delta = dset[torch.randint(0, len(dset), (n,), device="cuda", generator=g)]       # balanced offsets
        tau = taus[torch.randint(0, 3, (n,), device="cuda", generator=g)]
        tau = torch.minimum(tau, delta)
        tau = torch.where(tau < 15, torch.full_like(tau, 15), tau)
        ep, st = bank["ep"].cuda(), bank["step"].cuda(); N = len(Z)
        i = torch.randint(0, N - 230, (n,), device="cuda", generator=g)
        j, s, e25 = i + delta, i + tau, i + 25
        ok = (ep[j] == ep[i]) & (st[j] - st[i] == delta) & (ep[e25] == ep[i]) & (st[e25] - st[i] == 25)
        return i[ok], j[ok], s[ok], delta[ok], tau[ok]

    for stage, params in (("G", m.G.parameters()), ("q", m.q.parameters())):
        opt = torch.optim.AdamW(params, 3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        with torch.enable_grad():
            for _ in range(steps):
                i, j, s, delta, tau = batch()
                if stage == "G":
                    zs = m.subgoal(Z[i], Z[j], delta, tau)
                    loss = F.smooth_l1_loss(zs, Z[s], beta=0.05) + 0.1 * (1 - F.cosine_similarity(zs, Z[s], -1)).mean()
                else:
                    with torch.no_grad():
                        zs = m.subgoal(Z[i], Z[j], delta, tau)                         # generated targets (Gen100)
                    logits, mu, ls = m.mixture(Z[i], Z[j], delta, tau, zs)
                    a = act[i[:, None] + offs].reshape(len(i), -1)                       # 25 steps = 5 blocks
                    mask = (torch.arange(P, device="cuda")[None] < (tau // fs * Ab)[:, None]).float()
                    lp = -0.5 * (((a[:, None] - mu) / ls.exp()) ** 2 + 2 * ls + math.log(2 * math.pi))
                    lp = (lp * mask[:, None]).sum(-1)                                    # (B, M)
                    nll = -torch.logsumexp(torch.log_softmax(logits, -1) + lp, -1) / mask.sum(-1)
                    mae = ((mu - a[:, None]).abs() * mask[:, None]).sum(-1) / mask.sum(-1)[:, None]
                    loss = nll.mean() + 0.05 * mae.min(1).values.mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
        print(f"[sage] {stage} final loss {loss.item():.4f}", flush=True)
    if out:
        _save(m.state_dict(), out)
    return m.eval().requires_grad_(False)


def sage_schedule(H):
    """SAGE's PushT execution schedules (their Appendix A.4); 200 extends the 15-step pattern."""
    table = {25: [25], 50: [25, 25], 75: [15] * 5, 100: [15] * 5 + [25], 125: [15] * 7 + [20], 150: [15] * 10,
             200: [15] * 12 + [20]}
    if H in table:
        return table[H]
    return [25] * max(1, H // 25) if H <= 50 else [15] * (H // 15)


class SAGESolver(_SolverBase):
    """k_mode 'oracle': remaining offset D = H - elapsed and the paper's schedule for H. 'est': D from the steps-to-go
    regressor and tau = 15 when D > 50, else 25 (the schedule's pattern without knowing H)."""
    def __init__(self, jepa, sage, offset, fs, k_mode="oracle", kreg=None, S=300, iters=30, topk=30, seed=0):
        super().__init__(5)
        self.J, self.m, self.offset, self.fs_ = jepa, sage, offset, fs
        self.k_mode, self.kreg, self.S, self.iters, self.topk = k_mode, kreg, S, iters, topk
        self.gen = torch.Generator(device="cuda").manual_seed(seed)
        self.sched = sage_schedule(offset)
        self.n_iters, self.horizons = [], []

    def _tau(self, t, delta):
        if self.k_mode == "est":
            return torch.where(delta > 50, 15, 25).long()
        out = []
        for s in t.tolist():
            cum, tau = 0, self.sched[-1]
            for x in self.sched:
                if s < cum + x - 1e-6:
                    tau = x; break
                cum += x
            out.append(tau)
        return torch.tensor(out, device="cuda")

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        J, m = self.J, self.m; z0, zg = encode_pair(J, info_dict); B = len(z0); Ab = m.Ab
        t = info_dict["hist_t"].cuda().float() if "hist_t" in info_dict else torch.zeros(B, device="cuda")
        if self.k_mode == "est":
            delta = self.kreg.steps(z0.float(), zg.float()).round()
        else:
            delta = self.offset - t
        tau = self._tau(t, delta)
        din = torch.maximum(delta, tau.float())
        target = torch.where((delta <= tau)[:, None], zg, m.subgoal(z0, zg, din, tau))
        logits, mu, ls = m.mixture(z0, zg, din, tau, target)
        out = torch.zeros(B, 5, Ab); nbs = torch.zeros(B, dtype=torch.long)
        groups = []
        for nb in sorted(set((tau // self.fs_).tolist())):
            rr = torch.nonzero(tau // self.fs_ == nb)[:, 0]
            groups += [(nb, rr[s:s + 10]) for s in range(0, len(rr), 10)]
        for nb, r in groups:
            b = len(r); P = nb * Ab; S = self.S
            lg, mm, ss = logits[r], mu[r, :, :P], ls[r, :, :P].exp()
            comp = torch.multinomial(torch.softmax(lg, -1), S, replacement=True, generator=self.gen)     # (b, S)
            bi = torch.arange(b, device="cuda")[:, None]
            x = mm[bi, comp] + ss[bi, comp] * torch.randn(b, S, P, device="cuda", generator=self.gen)
            x[:, 0] = mm[torch.arange(b, device="cuda"), lg.argmax(-1)]
            e0 = z0[r].repeat_interleave(S, 0); tg = target[r]
            for it in range(self.iters):
                if it > 0:
                    x = mean[:, None] + std[:, None] * torch.randn(b, S, P, device="cuda", generator=self.gen)
                    x[:, 0] = mean
                zt = roll(J, e0, x.reshape(b * S, nb, Ab))[:, -1].reshape(b, S, -1)
                cost = ((zt - tg[:, None]) ** 2).sum(-1)
                el = x[bi, torch.topk(cost, self.topk, 1, largest=False).indices]
                mean, std = el.mean(1), el.std(1).clamp(min=1e-3)
            out[r.cpu(), :nb] = mean.reshape(b, nb, Ab).float().cpu(); nbs[r.cpu()] = nb
        self.n_iters.append(self.iters); self.horizons.append(float(nbs.float().mean()))
        return {"actions": out, "n_blocks": nbs}


# ==== LeFlow ====================================================================================================
def _temb(t, d=64):
    f = torch.exp(torch.linspace(0, math.log(1000), d // 2, device=t.device))
    return torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], -1)


class LeFlow(nn.Module):
    def __init__(self, D, Ab, H=5, h=1024):
        super().__init__()
        self.D, self.Ab, self.H = D, Ab, H
        self.v = _mlp((H - 1) * D + 2 * D + 64, (H - 1) * D, h, n=4, ln=True)
        self.g = _mlp(3 * D, Ab, 512, n=3, ln=True)

    def vel(self, u, t, z0, zg):
        return self.v(torch.cat([u, z0, zg, _temb(t)], -1))

    def idm(self, za, zb):
        return self.g(torch.cat([za, zb, zb - za], -1))

    def sample(self, z0, zg, steps=16, gen=None):
        u = torch.randn(z0.shape[0], (self.H - 1) * self.D, device=z0.device, generator=gen)
        for s in range(steps):
            t = torch.full((len(u),), s / steps, device=u.device)
            u = u + self.vel(u, t, z0, zg) / steps
        path = torch.cat([z0[:, None], u.reshape(len(u), self.H - 1, self.D), zg[:, None]], 1)
        return self.idm(path[:, :-1], path[:, 1:])                                    # (B, H, Ab)


def train_leflow(bank, fs, jepa, seed=0, kmax=25, steps=20000, bs=1024, out=None):
    """Paper setting: kmax = 25 (endpoint = the latent 5 blocks ahead). kmax > 25 also trains with far goals as the
    clamped endpoint, the interior being the next 4 block latents (our long-offset adaptation)."""
    steps = max(10, int(steps * SCALE))
    Z = bank["Z"].float().cuda(); act = bank["act"].float().cuda(); D = Z.shape[1]; Ab = act.shape[1] * fs; H = 5
    m = LeFlow(D, Ab, H).cuda()
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    jb = torch.arange(1, H, device="cuda") * fs; ao = torch.arange(fs, device="cuda")
    with torch.enable_grad():
        for _ in range(steps):
            i, j, k = _pairs(bank, bs, H * fs, kmax, g, extra=H * fs)
            n = len(i)
            u1 = Z[i[:, None] + jb].reshape(n, -1); u0 = torch.randn_like(u1)
            t = torch.rand(n, device="cuda", generator=g)
            ut = (1 - t[:, None]) * u0 + t[:, None] * u1
            lflow = ((m.vel(ut, t, Z[i], Z[j]) - (u1 - u0)) ** 2).mean()
            # inverse dynamics on a random block transition of the window, plus consistency through LeWM
            b = torch.randint(0, H, (n,), device="cuda", generator=g)
            za, zb = Z[i + b * fs], Z[i + (b + 1) * fs]
            a = act[(i + b * fs)[:, None] + ao].reshape(n, -1)
            ah = m.idm(za, zb)
            linv = ((ah - a) ** 2).mean()
            lcons = ((roll(jepa, za, ah[:, None])[:, 0] - zb) ** 2).mean()
            loss = lflow + linv + 0.1 * lcons
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
    print(f"[leflow] flow {lflow.item():.4f} inv {linv.item():.4f} cons {lcons.item():.4f}", flush=True)
    if out:
        _save(m.state_dict(), out)
    return m.eval().requires_grad_(False)


class LeFlowSolver(_SolverBase):
    def __init__(self, jepa, flow, N=64, chunk=2048, seed=0):
        super().__init__(flow.H); self.J, self.m, self.N, self.chunk = jepa, flow, N, chunk
        self.gen = torch.Generator(device="cuda").manual_seed(seed)
        self.n_iters, self.horizons = [], []

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        J, m, N = self.J, self.m, self.N; z0, zg = encode_pair(J, info_dict); B = len(z0)
        out = torch.zeros(B, m.H, m.Ab)
        for b in range(B):
            best_c, best_a = float("inf"), None
            for s in range(0, N, self.chunk):
                n = min(self.chunk, N - s)
                a = m.sample(z0[b:b + 1].expand(n, -1), zg[b:b + 1].expand(n, -1), gen=self.gen)
                c = ((roll(J, z0[b:b + 1].expand(n, -1), a)[:, -1] - zg[b]) ** 2).sum(-1)
                if c.min() < best_c:
                    best_c, best_a = float(c.min()), a[c.argmin()]
            out[b] = best_a.float().cpu()
        self.n_iters.append(1); self.horizons.append(m.H)
        return {"actions": out}


# ==== LePlanner =================================================================================================
def _tf(d, n, heads=8, p=0.1):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, p, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n)


class BehaviourGMM(nn.Module):
    """beta(b | z): 16-component diagonal Gaussian mixture over one action block given the latent before it."""
    def __init__(self, D, Ab, M=16, h=256):
        super().__init__()
        self.M, self.Ab = M, Ab
        self.net = nn.Sequential(nn.Linear(D, h), nn.GELU(), nn.Linear(h, M * (2 * Ab + 1)))
        self.register_buffer("c95", torch.tensor(0.0))

    def r(self, z, b):
        o = self.net(z); M, A = self.M, self.Ab
        lg = torch.log_softmax(o[:, :M], -1); mu, ls = o[:, M:].reshape(-1, M, 2, A).unbind(2); ls = ls.clamp(-5, 2)
        lp = (-0.5 * (((b[:, None] - mu) / ls.exp()) ** 2 + 2 * ls + math.log(2 * math.pi))).sum(-1)
        return -torch.logsumexp(lg + lp, -1) / A


class LePlanner(nn.Module):
    def __init__(self, D, Ab, lo, hi, H=5, d=256, K=3):
        super().__init__()
        self.D, self.Ab, self.H, self.K = D, Ab, H, K
        self.proj = nn.Linear(D, d); self.pos = nn.Parameter(torch.randn(2, d) * 0.02)      # context slot, goal token
        self.query = nn.Parameter(torch.randn(H, d) * 0.02)
        self.init_tf = _tf(d, 4)
        self.F_in = nn.Linear(d + 2 * D + 1, d); self.F = _tf(d, 4)
        self.G_in = nn.Linear(2 * d, d); self.G = _tf(d, 4)
        self.delta = nn.Linear(d, d); nn.init.normal_(self.delta.weight, 0, 0.01); nn.init.zeros_(self.delta.bias)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, Ab))
        self.eta = nn.Parameter(torch.zeros(K))
        self.register_buffer("c", (hi + lo) / 2); self.register_buffer("s", (hi - lo) / 2)

    def actions(self, Y):
        return self.c + self.s * torch.tanh(self.head(Y))

    def forward(self, J, z0, zg):
        """Returns per refinement k = 0..K: (actions (B, H, Ab), predicted latents (B, H, D), distances (B, H))."""
        B = len(z0); H = self.H
        cond = torch.stack([self.proj(z0) + self.pos[0], self.proj(zg) + self.pos[1]], 1)        # (B, 2, d)
        Y = self.init_tf(torch.cat([cond, self.query.expand(B, -1, -1)], 1))[:, 2:]
        outs = []
        for k in range(self.K + 1):
            a = self.actions(Y)
            zh = roll(J, z0, a)
            d = ((zh - zg[:, None]) ** 2).mean(-1)
            outs.append((a, zh, d))
            if k == self.K:
                break
            f = self.F(self.F_in(torch.cat([Y, zh, zh - zg[:, None], d[..., None]], -1)))
            g = self.G(torch.cat([cond, self.G_in(torch.cat([Y, f], -1))], 1))[:, 2:]
            Y = Y + torch.sigmoid(self.eta[k]) * self.delta(g)
        return outs


def train_leplanner(bank, fs, jepa, seed=0, qmax=5, steps=20000, bs=128, out=None, lam_h=0.5, lam_sup=0.01):
    """Paper setting: goal offsets q <= 5 blocks with the 2/3/5 curriculum. qmax > 5 adds goals beyond the 5-block
    plan (sampled uniformly up to qmax blocks after the curriculum); for those only the terminal distance is scored."""
    steps = max(10, int(steps * SCALE))
    Z = bank["Z"].float().cuda(); act = bank["act"].float().cuda(); D = Z.shape[1]; A = act.shape[1]; Ab = A * fs
    lo, hi = act.min(0).values.repeat(fs), act.max(0).values.repeat(fs)
    m = LePlanner(D, Ab, lo, hi).cuda(); beh = BehaviourGMM(D, Ab).cuda()
    if out and Path(out).exists():
        sd = torch.load(out); m.load_state_dict(sd["planner"]); beh.load_state_dict(sd["beh"])
        return m.eval().requires_grad_(False), beh.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed); H = m.H
    ao = torch.arange(fs, device="cuda")
    ep, st = bank["ep"].cuda(), bank["step"].cuda()
    hold = ep >= torch.quantile(ep.float().unique(), 0.95)                                # 5% episodes for c95
    with torch.enable_grad():                                                              # behaviour density
        bo = torch.optim.Adam(beh.parameters(), 1e-3)
        for _ in range(4000):
            i, _, _ = _pairs(bank, 256, fs, fs, g)
            i = i[~hold[i]]
            loss = beh.r(Z[i], act[i[:, None] + ao].reshape(len(i), -1)).mean()
            bo.zero_grad(); loss.backward(); bo.step()
    with torch.no_grad():
        i, _, _ = _pairs(bank, 200000, fs, fs, g); i = i[hold[i]][:20000]
        beh.c95.fill_(torch.quantile(beh.r(Z[i], act[i[:, None] + ao].reshape(len(i), -1)), 0.95))
    beh.eval().requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    rho = torch.tensor([2.0 ** k for k in range(m.K + 1)], device="cuda"); rho = rho / rho.sum()
    m.train()
    with torch.enable_grad():
        for it in range(steps):
            frac = it / steps
            qm = 2 if frac < 0.25 else (3 if frac < 0.5 else max(5, qmax))
            q = torch.randint(1, qm + 1, (2 * bs,), device="cuda", generator=g)
            i = torch.randint(0, len(Z) - qm * fs - 1, (2 * bs,), device="cuda", generator=g); j = i + q * fs
            ok = (ep[j] == ep[i]) & (st[j] - st[i] == q * fs)
            i, j, q = i[ok][:bs], j[ok][:bs], q[ok][:bs]
            outs = m(jepa, Z[i], Z[j])
            loss = 0.0
            qi = (q.clamp(max=H) - 1)
            later = (torch.arange(H, device="cuda")[None] > qi[:, None]) & (q[:, None] <= H)
            for kk, (a, zh, d) in enumerate(outs):
                arr = d.gather(1, qi[:, None])[:, 0]
                holdt = (d * later).sum(1) / later.sum(1).clamp(min=1)
                term = arr + lam_h * holdt
                prev = torch.cat([Z[i][:, None], zh[:, :-1]], 1)
                sup = F.relu(beh.r(prev.reshape(-1, D), a.reshape(-1, Ab)) - beh.c95).mean() if kk > 0 else 0.0
                loss = loss + rho[kk] * (term.mean() + lam_sup * sup)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
    print(f"[leplanner] final loss {float(loss):.4f} d_K {outs[-1][2].mean().item():.4f} c95 {beh.c95.item():.3f}",
          flush=True)
    if out:
        _save({"planner": m.state_dict(), "beh": beh.state_dict()}, out)
    return m.eval().requires_grad_(False), beh


class LePlannerSolver(_SolverBase):
    def __init__(self, jepa, planner):
        super().__init__(planner.H); self.J, self.m = jepa, planner
        self.n_iters, self.horizons = [], []

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        z0, zg = encode_pair(self.J, info_dict)
        a = self.m(self.J, z0, zg)[-1][0]
        self.n_iters.append(self.m.K + 1); self.horizons.append(self.m.H)
        return {"actions": a.float().cpu()}


# ==== SkiMo =====================================================================================================
class SkillDyn(nn.Module):
    def __init__(self, D, dz, h=1024):
        super().__init__()
        self.f = _mlp(D + dz, D, h, n=3, ln=True)

    def forward(self, z, u):
        return z + self.f(torch.cat([z, u], -1))


def train_skimo(bank, fs, prior, seed=0, steps=8000, chain=3, out=None):
    """Skill dynamics on frozen latents: codes are the frozen SPiRL encoder's posterior means of recorded chunks;
    trained with a `chain`-skill open-loop rollout loss (SkiMo trains its dynamics with multi-step consistency)."""
    steps = max(10, int(steps * SCALE))
    Z = bank["Z"].float().cuda(); act = bank["act"].float().cuda(); D = Z.shape[1]
    L = prior.Hc * fs
    m = SkillDyn(D, prior.dz).cuda()
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    offs = torch.arange(L, device="cuda")
    with torch.enable_grad():
        for _ in range(steps):
            i, _, _ = _pairs(bank, 4096, chain * L, chain * L, g)
            z = Z[i]; loss = 0.0
            for c in range(chain):
                s = i + c * L
                with torch.no_grad():
                    u, _ = prior.encode(Z[s], act[s[:, None] + offs].reshape(len(s), -1), None)
                z = m(z, u)
                loss = loss + ((z - Z[s + L]) ** 2).mean() / chain
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"[skimo] dyn loss {float(loss):.4f}", flush=True)
    if out:
        _save(m.state_dict(), out)
    return m.eval().requires_grad_(False)


class SkiMoSolver(_SolverBase):
    """CEM over chains of Hs skill codes (prior N(0, I)), scored by the learned skill dynamics alone (no LeWM calls);
    cost: closest approach ('min') or final skill ('last') latent distance to the goal. The first skill is executed,
    closed loop with a feedback decoder."""
    def __init__(self, jepa, prior, dyn, Hs=4, S=300, iters=30, topk=30, cost="min", seed=0):
        super().__init__(prior.Hc)
        self.J, self.pr, self.dyn, self.Hs, self.S, self.iters, self.topk, self.cost = jepa, prior, dyn, Hs, S, iters, topk, cost
        self.gen = torch.Generator(device="cuda").manual_seed(seed)
        self.n_iters, self.horizons = [], []

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        z0, zg = encode_pair(self.J, info_dict); B = len(z0); pr = self.pr; S, Hs, dz = self.S, self.Hs, pr.dz
        mu = torch.zeros(B, Hs, dz, device="cuda"); sd = torch.ones_like(mu); bi = torch.arange(B, device="cuda")[:, None]
        for it in range(self.iters):
            x = mu[:, None] + sd[:, None] * torch.randn(B, S, Hs, dz, device="cuda", generator=self.gen)
            x[:, 0] = mu
            z = z0.repeat_interleave(S, 0); xs = x.reshape(B * S, Hs, dz); ds = []
            for h in range(Hs):
                z = self.dyn(z, xs[:, h]); ds.append(((z - zg.repeat_interleave(S, 0)) ** 2).sum(-1))
            d = torch.stack(ds, 1).reshape(B, S, Hs)
            cost = d.min(-1).values if self.cost == "min" else d[..., -1]
            el = x[bi, torch.topk(cost, self.topk, 1, largest=False).indices]
            mu, sd = el.mean(1), el.std(1).clamp(min=1e-3)
        u = mu[:, 0]
        if pr.feedback:
            plan = torch.stack([pr.decode_block(z0, u, None, j) for j in range(pr.Hc)], 1)
        else:
            plan = pr.decode(z0, u, None).reshape(B, pr.Hc, -1)
        self.n_iters.append(self.iters); self.horizons.append(Hs * pr.Hc)
        skill = {"u": u.float().cpu(), "cv": None, "n": torch.full((B,), pr.Hc, dtype=torch.long)} if pr.feedback else None
        return {"actions": plan.float().cpu(), "skill": skill}
