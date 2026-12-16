"""Goal- and time-conditioned skill priors over 5-block action chunks, trained on frozen LeWM latents.

Both priors are conditional VAEs. The condition is the goal latent plus log1p(k) / 5.3, where k is the number of steps
left to the goal (hindsight relabelling, k ~ U[H * fs, kmax]).

FeedbackSkillPrior (behavioural data): the code u is inferred from the whole demonstrated chunk, but every block is
decoded from the latent observed at the start of that block, a_j = dec(z_j, c, u, j). During planning z_j comes from the
frozen predictor; during execution it is the real encoded observation.

ChunkPrior (exploration data): the whole chunk is decoded open loop from its start latent, plan = dec(z_0, c, u).
"""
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
        return self.dec(torch.cat([z0, c, u], -1))

    def encode(self, z0, plan, c):
        return self.enc(torch.cat([z0, c, plan], -1)).chunk(2, -1)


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
        return self.dec(torch.cat([zj, c, u, oh], -1))

    def encode(self, z0, plan, c):
        return self.enc(torch.cat([z0, c, plan], -1)).chunk(2, -1)


def train_prior(bank, fs, kind="feedback", H=5, dz=16, beta=0.03, kmax=150, steps=8000, out=None, seed=0):
    """Fit a prior on the long bank. kind: 'feedback' | 'chunk'. Cached at `out` if given."""
    Z = bank["Z"].float().cuda(); ep = bank["ep"].cuda(); st = bank["step"].cuda(); act = bank["act"].float().cuda()
    L = H * fs; A = act.shape[1]; P = L * A; D = Z.shape[1]
    cls = FeedbackSkillPrior if kind == "feedback" else ChunkPrior
    m = cls(D, P, H, dz, cond=D + 1).cuda()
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
            c = goal_time_cond(Z[j], k)
            B = len(i); plan = act[i[:, None] + offs].reshape(B, -1)
            mu, lv = m.encode(Z[i], plan, c)
            u = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            if kind == "feedback":
                zj = Z[i[:, None] + jb * fs].reshape(B * H, D)              # observed latent at each block start
                rec = m.decode_block(zj, u.repeat_interleave(H, 0), c.repeat_interleave(H, 0), jb.repeat(B)).reshape(B, -1)
            else:
                rec = m.decode(Z[i], u, c)
            kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1).mean()
            loss = ((rec - plan) ** 2).sum(-1).mean() / A + beta * kl
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"[prior] {kind} dz={dz} beta={beta}: rec/dim {((rec - plan) ** 2).mean().item():.4f} kl {kl.item():.2f}", flush=True)
    if out:
        tmp = f"{out}.tmp"; torch.save(m.state_dict(), tmp); Path(tmp).replace(out)
    return m.eval().requires_grad_(False)
