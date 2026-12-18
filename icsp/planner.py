"""One sampling planner for ICSP, its ablations and every training-free baseline, all on the frozen LeWM predictor.

ICSP (the paper's recipe) is decision='codes', update='cem', cost='min', horizon='deadline' (behavioural data) or
'nominal' (exploration data), select='mean'. CEM searches over a chain of skill codes, one per chunk of Hc blocks,
covering the remaining horizon; each chunk is decoded by the skill prior from the latent the predictor imagines at
that point.

Options
  decision  'codes' (continuous skill prior) | 'actions' (raw action blocks) | 'vq' (discrete action codes, TAP-style)
  update    'cem' | 'icem' (colored noise, elite memory, momentum, shift init, decaying population) | 'mppi'
            (softmax weights with temperature relative to the samples' cost spread, fixed sigma)
  init      'gauss' | 'bank' (first iteration: action segments of the bank frames nearest the current latent)
  cost      'min' (closest approach over the horizon) | 'last' (terminal block), plus nn_lambda * mean NN distance of
            the predicted latents to the bank (manifold penalty) when nn_lambda > 0
  horizon   'short' (fixed `horizon` blocks) | 'deadline' (remaining episode budget) | 'nominal' (k steps-to-go) |
            'max' (fixed Hmax blocks: uses neither k nor the budget, which is 2k in the standard protocol);
            long horizons are clamped to [horizon, Hmax]
  select    'mean' (final CEM mean / MPPI mean) | 'best' (lowest-cost sample seen) | 'shoot' (one round, best)
  k_mode    'oracle' (steps-to-go = offset - elapsed) | 'none' | 'est' (regressor); k_scale scales the oracle value

Budget: the predictor block evaluations per solve never exceed LeWM's 300 samples x 30 iterations x 5 blocks
(times budget_frac); iterations are set from the samples and the horizon.
"""
import math

import numpy as np
import torch
import stable_worldmodel as swm

from .priors import goal_time_cond

LEWM_BUDGET = 300 * 30 * 5


def colored_noise(shape, beta, gen, device):
    """Gaussian noise with power spectrum ~ 1/f^beta along dim -2 (time), unit variance per entry."""
    if beta == 0:
        return torch.randn(shape, device=device, generator=gen)
    T = shape[-2]
    f = torch.fft.rfftfreq(T, device=device); f[0] = f[1] if T > 1 else 1.0
    scale = f ** (-beta / 2)
    re = torch.randn(*shape[:-2], shape[-1], len(f), device=device, generator=gen)
    im = torch.randn(*shape[:-2], shape[-1], len(f), device=device, generator=gen)
    x = torch.fft.irfft((re + 1j * im) * scale, n=T, dim=-1)
    x = x / x.std(-1, keepdim=True).clamp(min=1e-6)
    return x.transpose(-1, -2)


class BankSegments:
    """Action segments of the bank frames nearest a query latent (used by init='bank')."""
    def __init__(self, bank, fs, ref=200000, seed=0):
        Z = bank["Z"]; n = len(Z)
        g = torch.Generator().manual_seed(seed)
        self.idx = torch.randperm(n, generator=g)[:ref].cuda()
        self.Z = Z.cuda()[self.idx].float(); self.Zsq = (self.Z ** 2).sum(1)
        ep = bank["ep"].cuda(); self.act = bank["act"].float().cuda(); self.fs = fs
        change = torch.ones(n, dtype=torch.bool, device="cuda"); change[:-1] = ep[1:] != ep[:-1]
        ends = torch.nonzero(change)[:, 0]
        self.end = ends[torch.searchsorted(ends, torch.arange(n, device="cuda"))]

    def __call__(self, z0, S, H):
        """z0 (b, D) -> (b, S, H, A_block) segments, zero-padded past the episode end."""
        d = self.Zsq[None] - 2 * z0.float() @ self.Z.T
        nb = self.idx[torch.topk(d, S, dim=1, largest=False).indices]              # (b, S) bank rows
        t = torch.arange(H * self.fs, device="cuda")
        rows = nb[..., None] + t                                                    # (b, S, H*fs)
        ok = rows <= self.end[nb][..., None]
        a = self.act[rows.clamp(max=len(self.act) - 1)] * ok[..., None]
        return a.reshape(*nb.shape, H, -1)


class Planner(swm.solver.CEMSolver):
    def __init__(self, *a, jepa=None, prior=None, offset=None, fs=5, Hmax=20, deadline=None, hist_size=3,
                 decision="codes", update="cem", init="gauss", cost="min", horizon_mode="deadline", select="mean",
                 k_mode="oracle", k_scale=1.0, kreg=None, budget_frac=1.0, bank_segments=None, nn=None, nn_lambda=0.0,
                 icem_beta=2.0, icem_keep=0.3, icem_momentum=0.1, icem_decay=1.25, mppi_temp=1.0, mppi_sigma=1.0,
                 vq_smooth=0.5, **k):
        super().__init__(*a, **k)
        self.jepa, self.prior, self.offset, self.fs_ = jepa, prior, offset, fs
        self.Hmax, self.deadline, self.hist_size = Hmax, deadline, hist_size
        self.decision, self.update, self.init, self.cost_kind = decision, update, init, cost
        self.horizon_mode, self.select = horizon_mode, select
        self.k_mode, self.k_scale, self.kreg, self.budget_frac = k_mode, k_scale, kreg, budget_frac
        self.bank_segments, self.nn, self.nn_lambda = bank_segments, nn, nn_lambda
        self.icem_beta, self.icem_keep, self.icem_momentum, self.icem_decay = icem_beta, icem_keep, icem_momentum, icem_decay
        self.mppi_temp, self.mppi_sigma, self.vq_smooth = mppi_temp, mppi_sigma, vq_smooth
        self._prev = {}                       # icem shift init: env -> (mean plan, block count)
        self.n_iters, self.horizons = [], []
        if decision in ("codes", "vq"):
            assert prior is not None
        if decision == "codes" and k_mode != "none" and getattr(prior, "cond", 0) > 0:
            assert getattr(prior, "use_k", True), "this prior has no k input: use k_mode none"

    # ---- time-to-goal and conditioning --------------------------------------------------------------------------
    def _k0(self, z0, zg, t_el):
        if self.k_mode == "none":
            return None
        if self.k_mode == "est":
            return self.kreg.steps(z0.float(), zg.float())
        return self.k_scale * (self.offset - t_el)

    def _cond(self, zg, k0, c, Hc):
        pr = self.prior
        if pr is None or getattr(pr, "cond", 0) == 0:
            return None
        if not getattr(pr, "use_k", True) or k0 is None:
            return zg
        return goal_time_cond(zg, (k0 - c * Hc * self.fs_).clamp(min=Hc * self.fs_))

    # ---- rollouts ----------------------------------------------------------------------------------------------
    def _step(self, e, a, aj):
        J = self.jepa
        a = aj if a is None else torch.cat([a, aj], 1)
        ae = J.action_encoder(a)
        return torch.cat([e, J.predict(e[:, -self.hist_size:], ae[:, -self.hist_size:])[:, -1:]], 1), a

    def _roll(self, e0, x, zg, k0, H, Hc, vq_first=None):
        """x: codes (B, C, dz) | actions (B, H, A) | vq tokens (B, C) long. Returns latents (B, 1+H, D), plan (B, H, A).
        vq_first: if given (a torch.Generator), tokens are sampled sequentially from the VQ prior at imagined latents
        and written into x in place (TAP-style first iteration)."""
        pr = self.prior; e, a = e0, None
        if self.decision == "actions":
            for h in range(H):
                e, a = self._step(e, a, x[:, h:h + 1])
            return e, x
        chunks = []
        for c in range(x.shape[1]):
            nb = min(Hc, H - c * Hc)
            if self.decision == "vq":
                if vq_first is not None and c > 0:
                    x[:, c] = torch.multinomial(torch.softmax(pr.logits(e[:, -1]), -1), 1, generator=vq_first)[:, 0]
                ch = pr.decode_tokens(e[:, -1], x[:, c]).reshape(x.shape[0], Hc, -1)
                chunks.append(ch)
                for j in range(nb):
                    e, a = self._step(e, a, ch[:, j:j + 1])
                continue
            cv = self._cond(zg, k0, c, Hc)
            if pr.feedback:
                blocks = []
                for j in range(nb):
                    aj = pr.decode_block(e[:, -1], x[:, c], cv, j)[:, None]
                    blocks.append(aj); e, a = self._step(e, a, aj)
                chunks.append(torch.cat(blocks, 1))
            else:
                ch = pr.decode(e[:, -1], x[:, c], cv).reshape(x.shape[0], Hc, -1)
                chunks.append(ch)
                for j in range(nb):
                    e, a = self._step(e, a, ch[:, j:j + 1])
        return e, torch.cat(chunks, 1)[:, :H]

    def _costs(self, e, zg, Hb, b, S, H):
        zt = e[:, 1:].reshape(b, S, H, -1)
        d = ((zt - zg[:, None, None]) ** 2).sum(-1)
        late = torch.arange(1, H + 1, device=d.device)[None, None] > Hb[:, None, None]
        if self.cost_kind == "min":
            c = d.masked_fill(late, float("inf")).min(-1).values
        else:
            c = d.gather(2, (Hb - 1)[:, None, None].expand(b, S, 1))[..., 0]
        if self.nn_lambda > 0:
            pen = self.nn(zt).masked_fill(late, 0).sum(-1) / Hb[:, None].float()
            c = c + self.nn_lambda * pen
        return c

    # ---- solve --------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        J = self.jepa; n = len(next(iter(info_dict.values()))); A = self.action_dim; dev = self.device
        dec = self.decision
        Hc = self.prior.P // A if dec in ("codes", "vq") else 1
        budget = int(self.budget_frac * LEWM_BUDGET)
        t_el = (info_dict["hist_t"].float() if "hist_t" in info_dict else torch.zeros(n)).to(dev)
        envs = info_dict["hist_env"].tolist() if "hist_env" in info_dict else list(range(n))
        z0a = J.encode({"pixels": info_dict["pixels"].to(dev).float()})["emb"][:, -1]
        zga = J.encode({"pixels": info_dict["goal"].to(dev).float()})["emb"][:, -1]
        k0a = self._k0(z0a, zga, t_el)
        if self.horizon_mode == "short":
            Hn = torch.full((n,), self.horizon, dtype=torch.long)
        elif self.horizon_mode == "max":                         # k-free: ignores both k and the episode budget
            Hn = torch.full((n,), self.Hmax, dtype=torch.long)
        else:
            if self.horizon_mode == "nominal" and k0a is not None:
                Tleft = k0a
            else:
                Tleft = (self.deadline if self.deadline is not None else self.offset) - t_el
            Hn = torch.ceil(Tleft / self.fs_).long().clamp(min=self.horizon, max=self.Hmax).cpu()
        out_plans = torch.zeros(n, int(Hn.max()), A)
        fb = dec == "codes" and self.prior.feedback
        skill = {"u": torch.zeros(n, self.prior.dz), "cv": None, "n": torch.zeros(n, dtype=torch.long)} if fb else None
        for s0 in range(0, n, self.batch_size):
            s1 = min(s0 + self.batch_size, n); b = s1 - s0
            Hb = Hn[s0:s1].to(dev); H = int(Hb.max())
            C = -(-H // Hc) if dec in ("codes", "vq") else H
            dz = self.prior.dz if dec == "codes" else A
            S0, topk = self.num_samples, self.topk
            budget_b = budget - (H if dec != "actions" else 0)      # the final decode rollout counts toward the budget
            # sample schedule within the block budget
            if self.select == "shoot":
                sched = [max(topk, budget_b // H)]
            elif self.update == "icem":
                sched, it = [], 0
                while True:
                    s_ = max(2 * topk, int(S0 * self.icem_decay ** (-it)))
                    if sum(sched) * H + s_ * H > budget_b and sched:
                        break
                    sched.append(s_); it += 1
            else:
                sched = [S0] * max(1, budget_b // (S0 * H))
            z0, zg = z0a[s0:s1], zga[s0:s1]
            k0 = None if k0a is None else k0a[s0:s1]
            bi = torch.arange(b, device=dev)[:, None]
            # initial distribution
            if dec == "vq":
                logp0 = torch.log_softmax(self.prior.logits(z0), -1)                  # (b, K)
                probs = logp0.exp()[:, None].expand(b, C, -1).clone()
            mu = torch.zeros(b, C, dz, device=dev); sd = torch.full((b, C, dz), float(self.var_scale), device=dev)
            if self.update == "mppi":
                sd = torch.full_like(sd, float(self.mppi_sigma))
            if self.update == "icem" and dec == "actions":
                for r, ei in enumerate(envs[s0:s1]):
                    if ei in self._prev and t_el[s0 + r] > 0:
                        pm, keep = self._prev[ei]
                        sh = pm[keep:keep + C]
                        mu[r, :len(sh)] = sh.to(dev)
            best_c = torch.full((b,), float("inf"), device=dev); best_x = None
            elites_prev = None
            for it, S in enumerate(sched):
                if dec == "vq":
                    x = torch.multinomial(probs.reshape(b * C, -1), S, replacement=True,
                                          generator=self.torch_gen).reshape(b, C, S).permute(0, 2, 1).contiguous()
                    x[:, 0] = probs.argmax(-1)
                else:
                    if self.update == "icem":
                        eps = colored_noise((b, S, C, dz), self.icem_beta, self.torch_gen, dev)
                    else:
                        eps = torch.randn(b, S, C, dz, device=dev, generator=self.torch_gen)
                    x = mu[:, None] + sd[:, None] * eps
                    x[:, 0] = mu
                    if self.init == "bank" and it == 0 and dec == "actions":
                        x[:, 1:] = self.bank_segments(z0, S - 1, H)
                    if self.update == "icem" and elites_prev is not None:
                        nk = min(elites_prev.shape[1], S - 1)
                        x[:, -nk:] = elites_prev[:, :nk]
                xf = x.reshape(b * S, *x.shape[2:])
                e0 = z0[:, None, None].expand(b, S, 1, -1).reshape(b * S, 1, -1)
                zgr = zg[:, None].expand(b, S, -1).reshape(b * S, -1)
                k0r = None if k0 is None else k0[:, None].expand(b, S).reshape(-1)
                first = self.torch_gen if (dec == "vq" and it == 0) else None
                e, pl = self._roll(e0, xf, zgr, k0r, H, Hc, vq_first=first)
                if first is not None:
                    x = xf.reshape(b, S, C)
                cost = self._costs(e, zg, Hb, b, S, H)
                kk = min(topk, S)
                idx = torch.topk(cost, kk, dim=1, largest=False).indices
                ex = x[bi, idx]
                cb = cost[bi[:, 0], idx[:, 0]]
                improve = cb < best_c
                if best_x is None:
                    best_x = ex[:, 0].clone()
                best_x[improve] = ex[improve, 0]; best_c = torch.minimum(best_c, cb)
                if dec == "vq":
                    freq = torch.nn.functional.one_hot(ex, probs.shape[-1]).float().mean(1)   # (b, C, K)
                    probs = (1 - self.vq_smooth) * probs + self.vq_smooth * freq
                elif self.update == "mppi":
                    cmin = cost.min(1, keepdim=True).values                          # temperature relative to the
                    spread = (cost.mean(1, keepdim=True) - cmin).clamp(min=1e-6)    # cost spread of the samples
                    w = torch.softmax(-(cost - cmin) / (self.mppi_temp * spread), 1)
                    mu = (w[..., None, None] * x).sum(1)
                else:
                    m_new, s_new = ex.mean(1), ex.std(1).clamp(min=1e-3)
                    if self.update == "icem":
                        a_ = self.icem_momentum
                        mu, sd = a_ * mu + (1 - a_) * m_new, a_ * sd + (1 - a_) * s_new
                        elites_prev = ex[:, :max(1, int(self.icem_keep * kk))]
                    else:
                        mu, sd = m_new, s_new
            self.n_iters.append(len(sched)); self.horizons.append(H)
            if self.select == "mean":
                xsel = probs.argmax(-1) if dec == "vq" else mu
            else:
                xsel = best_x
            if dec == "actions":
                plan = xsel
            else:
                _, plan = self._roll(z0[:, None], xsel.clone(), zg, k0, H, Hc)          # one extra rollout
            out_plans[s0:s1, :H] = plan.float().cpu()
            if self.update == "icem" and dec == "actions":
                for r, ei in enumerate(envs[s0:s1]):
                    self._prev[ei] = (xsel[r].detach().clone(), 5)
            if fb:
                cv = self._cond(zg, k0, 0, Hc)
                if cv is not None:
                    if skill["cv"] is None:
                        skill["cv"] = torch.zeros(n, cv.shape[1])
                    skill["cv"][s0:s1] = cv.float().cpu()
                skill["u"][s0:s1] = xsel[:, 0].float().cpu()
                skill["n"][s0:s1] = min(Hc, H)
        return {"actions": out_plans, "costs": [0.0] * n, "mean": [out_plans], "var": [out_plans * 0], "skill": skill}
