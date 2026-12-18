"""Goal-conditioned offline RL baselines on frozen LeWM latents: GCIQL and HIQL.

No IQL/IVL checkpoints are released for LeWM, so both are trained on the same latent bank as ICSP. One MDP step is one
action block (fs env steps). Following OGBench: sparse reward r = 0 at the goal and -1 otherwise, value goals mixed
from the current state (p=0.2), the same trajectory's future (p=0.5, geometric) and random bank states (p=0.3); actor
goals are uniform futures of the same trajectory; policies are extracted with advantage-weighted regression.

  GCIQL  Q(z, a, g), V(z, g) with expectile 0.9; actor pi(a | z, g) weighted by exp(alpha (Q - V)).
  HIQL   action-free value V(z, g) (GCIVL, expectile 0.7); high-level pi_h(z_{t+K} | z, g) weighted by
         exp(alpha (V(z_{t+K}, g) - V(z, g))); low-level pi_l(a | z, w) weighted by exp(alpha (V(z', w) - V(z, w))),
         with the subgoal w given directly as a frozen latent and K = 5 blocks (25 env steps).
"""
import copy
from pathlib import Path

import torch
import torch.nn as nn

from .baselines import _SolverBase, _save, encode_pair


def mlp(i, o, h=512, n=4):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class GCIQL(nn.Module):
    def __init__(self, D, A):
        super().__init__()
        self.q1, self.q2 = mlp(2 * D + A, 1), mlp(2 * D + A, 1)
        self.v = mlp(2 * D, 1)
        self.pi = mlp(2 * D, A)

    def q(self, z, a, g):
        x = torch.cat([z, g, a], -1)
        return torch.minimum(self.q1(x), self.q2(x))[:, 0]

    def act(self, z, g):
        return self.pi(torch.cat([z, g], -1))


class HIQL(nn.Module):
    def __init__(self, D, A):
        super().__init__()
        self.v1, self.v2 = mlp(2 * D, 1), mlp(2 * D, 1)
        self.hi = mlp(2 * D, D)
        self.lo = mlp(2 * D, A)

    def value(self, z, g):
        x = torch.cat([z, g], -1)
        return torch.minimum(self.v1(x), self.v2(x))[:, 0]

    def act(self, z, g):
        w = self.hi(torch.cat([z, g], -1))
        return self.lo(torch.cat([z, w], -1))


def expectile(diff, tau):
    w = torch.where(diff > 0, tau, 1 - tau)
    return (w * diff ** 2).mean()


class _Sampler:
    """Block-level transitions and OGBench-style goal relabelling over the bank."""
    def __init__(self, bank, fs, gamma, seed):
        self.Z = bank["Z"].float().cuda(); ep = bank["ep"].cuda(); act = bank["act"].float().cuda()
        self.fs, self.gamma = fs, gamma
        n = len(self.Z); self.n = n
        # last index of each frame's episode
        change = torch.ones(n, dtype=torch.bool, device="cuda"); change[:-1] = ep[1:] != ep[:-1]
        ends = torch.nonzero(change)[:, 0]
        self.end = ends[torch.searchsorted(ends, torch.arange(n, device="cuda"))]
        self.valid = torch.nonzero(self.end - torch.arange(n, device="cuda") >= fs)[:, 0]
        offs = torch.arange(fs, device="cuda")
        self.A = lambda i: act[i[:, None] + offs].reshape(len(i), -1)
        self.g = torch.Generator(device="cuda").manual_seed(seed)

    def batch(self, B):
        g, fs = self.g, self.fs
        i = self.valid[torch.randint(0, len(self.valid), (B,), device="cuda", generator=g)]
        nxt = i + fs
        left = (self.end[i] - i) // fs                                         # blocks left in the episode (>= 1)
        # value goals
        u = torch.rand(B, device="cuda", generator=g)
        geo = torch.distributions.Geometric(probs=torch.full((B,), 1 - self.gamma, device="cuda")).sample() + 1
        kt = torch.minimum(geo.long(), left)
        gi = torch.where(u < 0.2, i, torch.where(u < 0.7, i + kt * fs,
                         torch.randint(0, self.n, (B,), device="cuda", generator=g)))
        # actor goals: uniform future in the same trajectory
        ka = (torch.rand(B, device="cuda", generator=g) * left.float()).long() + 1
        ai = torch.minimum(i + ka * fs, self.end[i])
        return i, nxt, gi, ai


def train_gciql(bank, fs, steps=30000, B=1024, gamma=0.99, tau=0.9, alpha=3.0, out=None, seed=0):
    D, A = bank["Z"].shape[1], bank["act"].shape[1] * fs
    m = GCIQL(D, A).cuda(); m.alpha = alpha
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    torch.manual_seed(seed)
    S = _Sampler(bank, fs, gamma, seed); tgt = copy.deepcopy(m).requires_grad_(False)
    opt = torch.optim.Adam(m.parameters(), 3e-4); Z = S.Z
    with torch.enable_grad():
        for it in range(steps):
            i, nx, gi, ai = S.batch(B); a = S.A(i)
            z, zn, g = Z[i], Z[nx], Z[gi]
            r = (i == gi).float() - 1; mask = 1 - (i == gi).float()
            with torch.no_grad():
                qt = tgt.q(z, a, g)
                vn = m.v(torch.cat([zn, g], -1))[:, 0]
                y = r + gamma * mask * vn
            v = m.v(torch.cat([z, g], -1))[:, 0]
            lv = expectile(qt - v, tau)
            x = torch.cat([z, g, a], -1)
            lq = ((m.q1(x)[:, 0] - y) ** 2).mean() + ((m.q2(x)[:, 0] - y) ** 2).mean()
            ga = Z[ai]
            with torch.no_grad():
                adv = tgt.q(z, a, ga) - m.v(torch.cat([z, ga], -1))[:, 0]
                w = torch.exp(alpha * adv).clamp(max=100.0)
            lpi = (w * ((m.act(z, ga) - a) ** 2).mean(-1)).mean()
            loss = lv + lq + lpi
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for p, pt in zip(m.parameters(), tgt.parameters()):
                    pt.lerp_(p, 0.005)
    print(f"[gciql] v {lv.item():.3f} q {lq.item():.3f} pi {lpi.item():.3f}", flush=True)
    if out:
        _save(m.state_dict(), out)
    return m.eval().requires_grad_(False)


def train_hiql(bank, fs, steps=30000, B=1024, gamma=0.99, tau=0.7, alpha=3.0, K=5, out=None, seed=0):
    D, A = bank["Z"].shape[1], bank["act"].shape[1] * fs
    m = HIQL(D, A).cuda()
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    torch.manual_seed(seed)
    S = _Sampler(bank, fs, gamma, seed); tgt = copy.deepcopy(m).requires_grad_(False)
    opt = torch.optim.Adam(m.parameters(), 3e-4); Z = S.Z
    with torch.enable_grad():
        for it in range(steps):
            i, nx, gi, ai = S.batch(B); a = S.A(i)
            z, zn, g = Z[i], Z[nx], Z[gi]
            r = (i == gi).float() - 1; mask = 1 - (i == gi).float()
            with torch.no_grad():
                y = r + gamma * mask * tgt.value(zn, g)
                vt = tgt.value(z, g)
            x = torch.cat([z, g], -1)
            adv = y - vt                                                       # IVL expectile on the target value
            wv = torch.where(adv > 0, tau, 1 - tau)
            lv = sum((wv * (y - vh(x)[:, 0]) ** 2).mean() for vh in (m.v1, m.v2))
            # high level: subgoal K blocks ahead (capped at the episode end / actor goal)
            si = torch.minimum(torch.minimum(i + K * fs, ai), S.end[i])
            ga = Z[ai]; zs = Z[si]
            with torch.no_grad():
                wh = torch.exp(alpha * (m.value(zs, ga) - m.value(z, ga))).clamp(max=100.0)
                wl = torch.exp(alpha * (m.value(zn, zs) - m.value(z, zs))).clamp(max=100.0)
            lh = (wh * ((m.hi(torch.cat([z, ga], -1)) - zs) ** 2).mean(-1)).mean()
            ll = (wl * ((m.lo(torch.cat([z, zs], -1)) - a) ** 2).mean(-1)).mean()
            loss = lv + lh + ll
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for p, pt in zip(m.parameters(), tgt.parameters()):
                    pt.lerp_(p, 0.005)
    print(f"[hiql] v {lv.item():.3f} hi {lh.item():.3f} lo {ll.item():.3f}", flush=True)
    if out:
        _save(m.state_dict(), out)
    return m.eval().requires_grad_(False)


class GCRLSolver(_SolverBase):
    """Executes a GCIQL / HIQL actor one block at a time (closed loop)."""
    def __init__(self, jepa, agent):
        super().__init__(1); self.jepa, self.agent = jepa, agent

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        z0, zg = encode_pair(self.jepa, info_dict)
        return {"actions": self.agent.act(z0, zg)[:, None].float().cpu()}
