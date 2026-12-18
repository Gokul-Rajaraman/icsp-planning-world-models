"""Receding-horizon policy for ICSP.

Two additions to stable_worldmodel's WorldModelPolicy:
  1. The solver receives the elapsed episode time (hist_t) so it can size the horizon and the steps-to-go condition.
  2. Closed-loop skill execution: with a FeedbackSkillPrior, every block after the first is re-decoded from the real
     encoded observation using the skill code the planner chose, a_j = dec(z_j^real, c, u, j).
"""
import numpy as np
import torch
import stable_worldmodel as swm


class ICSPPolicy(swm.policy.WorldModelPolicy):
    def __init__(self, *a, jepa=None, feedback_prior=None, **k):
        super().__init__(*a, **k)
        self.jepa, self.fb = jepa, feedback_prior
        self._t, self._skill, self._stepin = 0, {}, {}
        self.n_solves = self.n_feedback = 0

    def _feedback(self, info_dict, dead, fs):
        chk = [i for i in range(self.env.num_envs) if not dead[i] and i in self._skill
               and len(self._action_buffer[i]) >= fs and self._stepin[i] > 0 and self._stepin[i] % fs == 0
               and self._stepin[i] // fs < self._skill[i]["n"]]
        if not chk:
            return
        with torch.inference_mode():
            zo = self.jepa.encode({"pixels": info_dict["pixels"][chk].cuda().float()})["emb"][:, -1]
            u = torch.stack([self._skill[i]["u"] for i in chk]).cuda()
            cv = None if self._skill[chk[0]]["cv"] is None else torch.stack([self._skill[i]["cv"] for i in chk]).cuda()
            j = torch.tensor([self._stepin[i] // fs for i in chk], device="cuda")
            ab = self.fb.decode_block(zo, u, cv, j).float().cpu().clone()
        for r, i in enumerate(chk):
            rest = list(self._action_buffer[i])[fs:]; self._action_buffer[i].clear()
            self._action_buffer[i].extend(list(ab[r].reshape(fs, -1)) + rest)
        self.n_feedback += len(chk)

    def get_action(self, info_dict, **kwargs):
        info_dict = self._prepare_info(info_dict)
        n_envs = self.env.num_envs; fs = self.cfg.action_block
        flush = info_dict.pop("_needs_flush", None)
        if flush is not None:
            for i in range(n_envs):
                if flush[i]:
                    self._action_buffer[i].clear(); self._skill.pop(i, None); self._stepin.pop(i, None)
        term = info_dict.get("terminated")
        dead = np.asarray(term, dtype=bool) if term is not None else np.zeros(n_envs, dtype=bool)
        if self.fb is not None and self._skill:
            self._feedback(info_dict, dead, fs)
        replan = [i for i in range(n_envs) if len(self._action_buffer[i]) == 0 and not dead[i]]
        if replan:
            idx = torch.as_tensor(replan, dtype=torch.long)
            sliced = {}
            for k, v in info_dict.items():
                if torch.is_tensor(v):
                    sliced[k] = v[idx]
                elif isinstance(v, np.ndarray):
                    sliced[k] = v[replan]
                elif isinstance(v, list):
                    sliced[k] = [v[i] for i in replan]
                else:
                    sliced[k] = v
            sliced["hist_t"] = torch.full((len(replan),), float(self._t))
            sliced["hist_env"] = idx.clone()
            out = self.solver(sliced, init_action=None)
            self.n_solves += len(replan)
            sk = out.get("skill") if isinstance(out, dict) else None
            if self.fb is not None and sk is not None:
                for r, i in enumerate(replan):
                    self._skill[i] = dict(u=sk["u"][r], cv=None if sk["cv"] is None else sk["cv"][r], n=int(sk["n"][r]))
                    self._stepin[i] = 0
            plan = out["actions"][:, :self.cfg.receding_horizon].reshape(len(replan), self.flatten_receding_horizon, -1)
            nb = out.get("n_blocks") if isinstance(out, dict) else None           # variable-length options (SAGE)
            for r, i in enumerate(replan):
                self._action_buffer[i].extend(plan[r] if nb is None else plan[r][:int(nb[r]) * fs])
        action = torch.zeros((n_envs, self.env.single_action_space.shape[-1]))
        for i in range(n_envs):
            if not dead[i]:
                action[i] = self._action_buffer[i].popleft()
                if i in self._stepin:
                    self._stepin[i] += 1
        self._t += 1
        action = action.reshape(*self.env.action_space.shape).float().numpy()
        if "action" in self.process:
            action = self.process["action"].inverse_transform(action)
        return action
