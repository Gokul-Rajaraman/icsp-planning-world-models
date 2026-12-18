"""Compute accounting and plan diagnostics shared by every method.

BlockCounter wraps the frozen predictor and counts predicted latent blocks, so the budget each planner spends per
replan is measured rather than assumed. PlanDiag wraps any solver and, after each solve, rolls the returned plan
through the predictor (not counted) to measure how far the imagined latents sit from the training bank.
"""
import time

import numpy as np
import torch


class BlockCounter:
    """Counts new latent blocks produced by jepa.predict (one per sample per call)."""
    def __init__(self, jepa):
        self.jepa, self.n, self.on = jepa, 0, True
        self._predict = jepa.predict

        def predict(emb, act_emb):
            if self.on:
                self.n += emb.shape[0]
            return self._predict(emb, act_emb)
        jepa.predict = predict

    def paused(self):
        c = self

        class _P:
            def __enter__(self):
                self.prev = c.on; c.on = False

            def __exit__(self, *a):
                c.on = self.prev
        return _P()


class BankNN:
    """Squared L2 distance to the nearest of up to n_ref bank latents."""
    def __init__(self, bank, n_ref=100000, seed=0):
        Z = bank["Z"]
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(Z), generator=g)[:n_ref]
        self.ref = Z[idx].float().cuda()
        self.ref_sq = (self.ref ** 2).sum(1)

    @torch.inference_mode()
    def __call__(self, z):
        """z (..., D) -> (...) nearest-neighbour squared distance."""
        shp = z.shape[:-1]; z = z.reshape(-1, z.shape[-1]).float()
        out = []
        for s in range(0, len(z), 4096):
            q = z[s:s + 4096]
            d = (q ** 2).sum(1, keepdim=True) - 2 * q @ self.ref.T + self.ref_sq[None]
            out.append(d.min(1).values.clamp(min=0))
        return torch.cat(out).reshape(shp)


class PlanDiag:
    """Solver wrapper: forwards every call, then logs the planned rollout's distance to the bank."""
    def __init__(self, base, jepa, nn, counter, planning=True):
        self.base, self.jepa, self.nn, self.counter, self.planning = base, jepa, nn, counter, planning
        self.nn_plan, self.nn_real, self.solves, self.wall = [], [], 0, 0.0
        self.peak = 0                                       # peak GPU memory allocated during solve (bytes)

    def configure(self, **kw):
        self.base.configure(**kw)

    action_dim = property(lambda self: self.base.action_dim)
    n_envs = property(lambda self: self.base.n_envs)
    horizon = property(lambda self: self.base.horizon)

    def __getattr__(self, k):
        return getattr(self.__dict__["base"], k)

    def __call__(self, *a, **k):
        return self.solve(*a, **k)

    def solve(self, info_dict, init_action=None):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        out = self.base.solve(info_dict, init_action)
        torch.cuda.synchronize(); self.wall += time.time() - t0
        self.peak = max(self.peak, torch.cuda.max_memory_allocated())
        n = len(out["actions"]); self.solves += n
        with self.counter.paused(), torch.inference_mode():
            J = self.jepa
            z0 = J.encode({"pixels": info_dict["pixels"].cuda().float()})["emb"][:, -1]
            self.nn_real += self.nn(z0).tolist()
            if self.planning:
                acts = out["actions"].cuda().float()                         # (n, H, A), zero-padded per env
                valid = acts.abs().sum(-1) > 0
                e, a = z0[:, None], None
                for h in range(acts.shape[1]):
                    a = acts[:, h:h + 1] if a is None else torch.cat([a, acts[:, h:h + 1]], 1)
                    e = torch.cat([e, J.predict(e[:, -3:], J.action_encoder(a)[:, -3:])[:, -1:]], 1)
                d = self.nn(e[:, 1:])
                self.nn_plan += ((d * valid).sum(1) / valid.sum(1).clamp(min=1)).tolist()
        return out

    def stats(self):
        return dict(nn_plan=float(np.mean(self.nn_plan)) if self.nn_plan else None,
                    nn_real=float(np.mean(self.nn_real)) if self.nn_real else None,
                    env_solves=self.solves,
                    blocks_per_replan=self.counter.n / max(1, self.solves),
                    wall_per_replan=self.wall / max(1, self.solves), wall_total=self.wall,
                    peak_mem_gb=self.peak / 2 ** 30)
