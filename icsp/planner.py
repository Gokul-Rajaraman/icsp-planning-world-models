"""ICSP: Imagined Closed-Loop Skill Planning over a frozen LeWM world model.

CEM searches over a chain of C skill codes (one per 5-block chunk) that covers the whole remaining horizon. Each chunk is
decoded by the skill prior from the latent the frozen predictor imagines at that point, so sampled plans react to their
own predicted outcome and stay close to the data the predictor was trained on.

  horizon   H = clamp(ceil(T_left / fs), horizon, Hmax) blocks, where T_left is the time to the deadline (episode budget)
            when `deadline` is set, else the time to the goal's nominal arrival (`offset`).
  cost      closest approach: min over predicted blocks of ||z_t - z_goal||^2.
  budget    the number of predictor block evaluations per solve equals LeWM's CEM (num_samples * n_steps * horizon),
            so the iteration count is floor(n_steps * horizon / H).
  output    the plan decoded from the final elite-mean code, plus the first chunk's skill code for closed-loop execution.
"""
import torch
import stable_worldmodel as swm

from .priors import goal_time_cond


class ICSPSolver(swm.solver.CEMSolver):
    def __init__(self, *a, jepa=None, prior=None, offset=None, fs=5, Hmax=20, deadline=None, hist_size=3, **k):
        super().__init__(*a, **k)
        self.jepa, self.prior, self.offset, self.fs_ = jepa, prior, offset, fs
        self.Hmax, self.deadline, self.hist_size = Hmax, deadline, hist_size
        self.n_iters = []

    def _cond(self, zg, t_el, c, Hc):
        """Goal + steps-to-go condition for chunk c, counted from the nominal arrival time."""
        k = (self.offset - t_el - c * Hc * self.fs_).clamp(min=Hc * self.fs_)
        return goal_time_cond(zg, k)

    def _roll(self, e0, u, zg, t_el, H, Hc):
        """Decode the code chain u (B, C, dz) through the predictor. Returns latents (B, 1 + H, D) and plans (B, H, A)."""
        J, pr = self.jepa, self.prior
        e, a, chunks = e0, None, []
        for c in range(u.shape[1]):
            cv = self._cond(zg, t_el, c, Hc)
            if pr.feedback:
                blocks = []
                for j in range(min(Hc, H - c * Hc)):
                    aj = pr.decode_block(e[:, -1], u[:, c], cv, j)[:, None]
                    blocks.append(aj)
                    a = aj if a is None else torch.cat([a, aj], 1)
                    ae = J.action_encoder(a)
                    e = torch.cat([e, J.predict(e[:, -self.hist_size:], ae[:, -self.hist_size:])[:, -1:]], 1)
                chunks.append(torch.cat(blocks, 1))
            else:
                ch = pr.decode(e[:, -1], u[:, c], cv).reshape(u.shape[0], Hc, -1)
                chunks.append(ch)
                for j in range(min(Hc, H - c * Hc)):
                    a = ch[:, j:j + 1] if a is None else torch.cat([a, ch[:, j:j + 1]], 1)
                    ae = J.action_encoder(a)
                    e = torch.cat([e, J.predict(e[:, -self.hist_size:], ae[:, -self.hist_size:])[:, -1:]], 1)
        return e, torch.cat(chunks, 1)[:, :H]

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        J = self.jepa; n = len(next(iter(info_dict.values())))
        A, dz = self.action_dim, self.prior.dz; Hc = self.prior.P // A; S = self.num_samples
        t_el = info_dict["hist_t"].float() if "hist_t" in info_dict else torch.zeros(n)
        t_end = self.deadline if self.deadline is not None else self.offset
        Hn = torch.ceil((t_end - t_el) / self.fs_).long().clamp(min=self.horizon, max=self.Hmax)
        out_plans = torch.zeros(n, int(Hn.max()), A)
        skill = {"u": torch.zeros(n, dz), "cv": None, "n": torch.zeros(n, dtype=torch.long)} if self.prior.feedback else None
        budget = self.n_steps * self.horizon * S
        for s0 in range(0, n, self.batch_size):
            s1 = min(s0 + self.batch_size, n); b = s1 - s0
            Hb = Hn[s0:s1].to(self.device); H = int(Hb.max()); C = -(-H // Hc)
            z0 = J.encode({"pixels": info_dict["pixels"][s0:s1].to(self.device).float()})["emb"][:, -1]
            zg = J.encode({"pixels": info_dict["goal"][s0:s1].to(self.device).float()})["emb"][:, -1]
            te = t_el[s0:s1].to(self.device)
            e0 = z0[:, None, None].expand(b, S, 1, -1).reshape(b * S, 1, -1)
            zgr = zg[:, None].expand(b, S, -1).reshape(b * S, -1)
            ter = te[:, None].expand(b, S).reshape(-1)
            late = torch.arange(1, H + 1, device=self.device)[None, None] > Hb[:, None, None]
            mu = torch.zeros(b, C, dz, device=self.device); sd = torch.ones(b, C, dz, device=self.device) * self.var_scale
            bi = torch.arange(b, device=self.device)[:, None]
            spent, it = 0, 0
            while spent + S * H <= budget or it == 0:
                u = mu[:, None] + sd[:, None] * torch.randn(b, S, C, dz, device=self.device, generator=self.torch_gen)
                u[:, 0] = mu
                e, _ = self._roll(e0, u.reshape(b * S, C, dz), zgr, ter, H, Hc)
                d = ((e[:, 1:].reshape(b, S, H, -1) - zg[:, None, None]) ** 2).sum(-1)
                cost = d.masked_fill(late, float("inf")).min(-1).values             # closest approach
                spent += S * H; it += 1
                idx = torch.topk(cost, self.topk, dim=1, largest=False).indices
                eu = u[bi, idx]; mu, sd = eu.mean(1), eu.std(1).clamp(min=1e-3)
            self.n_iters.append(it)
            _, plan = self._roll(z0[:, None], mu, zg, te, H, Hc)                     # elite-mean plan (one extra rollout)
            out_plans[s0:s1, :H] = plan.float().cpu()
            if skill is not None:
                cv = self._cond(zg, te, 0, Hc)
                if skill["cv"] is None:
                    skill["cv"] = torch.zeros(n, cv.shape[1])
                skill["u"][s0:s1] = mu[:, 0].float().cpu(); skill["cv"][s0:s1] = cv.float().cpu()
                skill["n"][s0:s1] = min(Hc, H)
        return {"actions": out_plans, "costs": [0.0] * n, "mean": [out_plans], "var": [out_plans * 0], "skill": skill}
