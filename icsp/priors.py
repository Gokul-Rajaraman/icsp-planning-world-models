"""Goal- and time-conditioned skill priors over 5-block action chunks, trained on frozen LeWM latents.

Both priors are conditional VAEs. The condition is the goal latent plus log1p(k) / 5.3, where k is the number of steps
left to the goal (hindsight relabelling, k ~ U[H * fs, kmax]).

FeedbackSkillPrior (behavioural data): the code u is inferred from the whole demonstrated chunk, but every block is
decoded from the latent observed at the start of that block, a_j = dec(z_j, c, u, j). During planning z_j comes from the
frozen predictor; during execution it is the real encoded observation.

ChunkPrior (exploration data): the whole chunk is decoded open loop from its start latent, plan = dec(z_0, c, u).
"""
import os
from pathlib import Path

import torch
import torch.nn as nn

LOGK_SCALE = 5.3


def goal_time_cond(zg, k):
    """Goal latent (B, D) and steps-to-go k (B,) -> condition vector (B, D + 1)."""
    return torch.cat([zg, (torch.log1p(k.float()) / LOGK_SCALE)[:, None]], 1)


def _mlp(i, o, h=1024):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class ChunkPrior(nn.Module):
    feedback = False

    def __init__(self, D, P, Hc, dz=64, cond=0):
        super().__init__()
        self.dz, self.P, self.Hc, self.cond = dz, P, Hc, cond
        self.enc = _mlp(D + cond + P, 2 * dz)
        self.dec = _mlp(D + cond + dz, P)

    def decode(self, z0, u, c):
        return self.dec(torch.cat([z0, u] if c is None else [z0, c, u], -1))

    def encode(self, z0, plan, c):
        return self.enc(torch.cat([z0, plan] if c is None else [z0, c, plan], -1)).chunk(2, -1)


class FeedbackSkillPrior(nn.Module):
    feedback = True

    def __init__(self, D, P, Hc, dz=16, cond=0):
        super().__init__()
        self.dz, self.P, self.Hc, self.cond = dz, P, Hc, cond
        self.enc = _mlp(D + cond + P, 2 * dz)
        self.dec = _mlp(D + cond + dz + Hc, P // Hc)

    def decode_block(self, zj, u, c, j):
        """zj (B, D), u (B, dz), c (B, cond), j (B,) long or int -> actions of block j (B, P // Hc)."""
        if not torch.is_tensor(j):
            j = torch.full((zj.shape[0],), int(j), device=zj.device, dtype=torch.long)
        oh = nn.functional.one_hot(j.long(), self.Hc).to(zj.dtype)
        return self.dec(torch.cat([zj, u, oh] if c is None else [zj, c, u, oh], -1))

    def encode(self, z0, plan, c):
        return self.enc(torch.cat([z0, plan] if c is None else [z0, c, plan], -1)).chunk(2, -1)


def prior_name(task, kind, dz, H=5, use_k=True, seed=0, use_goal=True):
    tag = "" if (use_goal and use_k) else ("_nok" if use_goal else "_nogoal")
    return f"{task}_{kind}_dz{dz}_H{H}{tag}_s{seed}.pt"


def train_prior(bank, fs, kind="feedback", H=5, dz=16, beta=0.03, kmax=150, steps=8000, out=None, seed=0, use_k=True,
                use_goal=True):
    """Fit a prior on the long bank. kind: 'feedback' | 'chunk'; H blocks per code; use_k=False drops the time-to-goal
    input (goal latent only); use_goal=False drops both (state-conditioned skill prior, SPiRL-style).
    Cached at `out` if given."""
    use_k = use_k and use_goal
    Z = bank["Z"].float().cuda(); ep = bank["ep"].cuda(); st = bank["step"].cuda(); act = bank["act"].float().cuda()
    L = H * fs; A = act.shape[1]; P = L * A; D = Z.shape[1]
    cls = FeedbackSkillPrior if kind == "feedback" else ChunkPrior
    m = cls(D, P, H, dz, cond=(D + 1 if use_k else D) if use_goal else 0).cuda()
    m.use_k = use_k
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(Z); offs = torch.arange(L, device="cuda"); jb = torch.arange(H, device="cuda")
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(0, n - L - 1, (4096,), device="cuda", generator=g)
            i = i[(ep[i + L] == ep[i]) & (st[i + L] - st[i] == L)]
            k = torch.randint(L, kmax + 1, (len(i),), device="cuda", generator=g); j = (i + k).clamp(max=n - 1)
            ok = (ep[j] == ep[i]) & (st[j] - st[i] == k); i, j, k = i[ok], j[ok], k[ok]
            c = (goal_time_cond(Z[j], k) if use_k else Z[j]) if use_goal else None
            B = len(i); plan = act[i[:, None] + offs].reshape(B, -1)
            mu, lv = m.encode(Z[i], plan, c)
            u = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            if kind == "feedback":
                zj = Z[i[:, None] + jb * fs].reshape(B * H, D)              # observed latent at each block start
                rec = m.decode_block(zj, u.repeat_interleave(H, 0), None if c is None else c.repeat_interleave(H, 0),
                                     jb.repeat(B)).reshape(B, -1)
            else:
                rec = m.decode(Z[i], u, c)
            kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1).mean()
            loss = ((rec - plan) ** 2).sum(-1).mean() / A + beta * kl
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"[prior] {kind} dz={dz} beta={beta}: rec/dim {((rec - plan) ** 2).mean().item():.4f} kl {kl.item():.2f}", flush=True)
    if out:
        tmp = f"{out}.{os.getpid()}.tmp"; torch.save(m.state_dict(), tmp); Path(tmp).replace(out)
    return m.eval().requires_grad_(False)


class KRegressor(nn.Module):
    """Estimates steps-to-go from (z_t, z_goal): predicts log1p(k) / 5.3. Used by the k-estimated ablation."""
    def __init__(self, D, h=1024):
        super().__init__()
        self.net = _mlp(3 * D, 1, h)

    def forward(self, z, g):
        return self.net(torch.cat([z, g, g - z], -1))[:, 0]

    def steps(self, z, g):
        return torch.expm1(self(z, g).clamp(min=0) * LOGK_SCALE)


def train_kreg(bank, kmin=5, kmax=200, steps=8000, out=None, seed=0):
    Z = bank["Z"].float().cuda(); ep = bank["ep"].cuda(); st = bank["step"].cuda()
    m = KRegressor(Z.shape[1]).cuda()
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(Z)
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(0, n - kmax - 1, (4096,), device="cuda", generator=g)
            k = torch.randint(kmin, kmax + 1, (4096,), device="cuda", generator=g)
            j = i + k
            ok = (ep[j] == ep[i]) & (st[j] - st[i] == k); i, j, k = i[ok], j[ok], k[ok]
            loss = ((m(Z[i], Z[j]) - torch.log1p(k.float()) / LOGK_SCALE) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"[kreg] final mse {loss.item():.4f} (log1p(k)/5.3 units)", flush=True)
    if out:
        tmp = f"{out}.{os.getpid()}.tmp"; torch.save(m.state_dict(), tmp); Path(tmp).replace(out)
    return m.eval().requires_grad_(False)


class VQPrior(nn.Module):
    """TAP-style discrete action codes: a VQ-VAE over chunks of Hc blocks of actions, decoded open loop from the chunk's
    start latent, plus a state-conditioned categorical prior over codes. Action codes only (no goal, no k)."""
    feedback = False
    cond = 0

    def __init__(self, D, P, Hc, K=512, de=64):
        super().__init__()
        self.P, self.Hc, self.K, self.dz = P, Hc, K, de
        self.enc = _mlp(D + P, de)
        self.codebook = nn.Embedding(K, de); self.codebook.weight.data.uniform_(-1 / K, 1 / K)
        self.dec = _mlp(D + de, P)
        self.prior = _mlp(D, K)

    def quantize(self, h):
        d = (h ** 2).sum(1, keepdim=True) - 2 * h @ self.codebook.weight.T + (self.codebook.weight ** 2).sum(1)[None]
        tok = d.argmin(1)
        return tok, self.codebook(tok)

    def decode_tokens(self, z0, tok):
        return self.dec(torch.cat([z0, self.codebook(tok)], -1))

    def logits(self, z0):
        return self.prior(z0)


def train_vq(bank, fs, H=5, K=512, steps=8000, prior_steps=4000, out=None, seed=0):
    Z = bank["Z"].float().cuda(); ep = bank["ep"].cuda(); st = bank["step"].cuda(); act = bank["act"].float().cuda()
    L = H * fs; A = act.shape[1]; P = L * A; D = Z.shape[1]
    m = VQPrior(D, P, H, K).cuda()
    if out and Path(out).exists():
        m.load_state_dict(torch.load(out)); return m.eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed); torch.manual_seed(seed)
    n = len(Z); offs = torch.arange(L, device="cuda")

    def batch():
        i = torch.randint(0, n - L - 1, (4096,), device="cuda", generator=g)
        i = i[(ep[i + L] == ep[i]) & (st[i + L] - st[i] == L)]
        return i, act[i[:, None] + offs].reshape(len(i), -1)

    vq_params = list(m.enc.parameters()) + list(m.codebook.parameters()) + list(m.dec.parameters())
    opt = torch.optim.AdamW(vq_params, 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():
        for it in range(steps):
            i, plan = batch()
            h = m.enc(torch.cat([Z[i], plan], -1))
            tok, q = m.quantize(h)
            qs = h + (q - h).detach()                                           # straight-through
            rec = m.dec(torch.cat([Z[i], qs], -1))
            loss = ((rec - plan) ** 2).sum(-1).mean() / A + ((q - h.detach()) ** 2).sum(-1).mean() \
                + 0.25 * ((h - q.detach()) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if it % 1000 == 999:                                                # re-seed dead codes from the batch
                with torch.no_grad():
                    used = torch.bincount(tok, minlength=K) > 0
                    dead = torch.nonzero(~used)[:, 0]
                    if len(dead):
                        m.codebook.weight.data[dead] = h[torch.randint(0, len(h), (len(dead),), device="cuda", generator=g)].detach()
        rec_dim = ((rec - plan) ** 2).mean().item()
        po = torch.optim.AdamW(m.prior.parameters(), 3e-4, weight_decay=1e-4)
        for it in range(prior_steps):
            i, plan = batch()
            with torch.no_grad():
                tok, _ = m.quantize(m.enc(torch.cat([Z[i], plan], -1)))
            lp = nn.functional.cross_entropy(m.prior(Z[i]), tok)
            po.zero_grad(); lp.backward(); po.step()
    used = int((torch.bincount(tok, minlength=K) > 0).sum())
    print(f"[vq] rec/dim {rec_dim:.4f} codes used {used}/{K} prior ce {lp.item():.3f}", flush=True)
    if out:
        tmp = f"{out}.{os.getpid()}.tmp"; torch.save(m.state_dict(), tmp); Path(tmp).replace(out)
    return m.eval().requires_grad_(False)
