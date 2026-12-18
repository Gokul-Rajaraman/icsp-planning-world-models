"""Released checkpoints of other methods, run inside this harness on the same frozen LeWM instance as every other method
(so the predictor calls they make are counted by BlockCounter and their wall-clock is measured the same way).

  LeFlowReleased  the authors' LeFlow planner (github.com/hsiangwei0903/LeFlow, weights huggingface.co/hsiangwei0903/LeFlow,
                  H = 5 blocks, 64 proposals, 16 flow steps, rollout-goal reranking: their config/eval/solver/latent_flow.yaml).
                  Only the flow and inverse-dynamics state dicts are taken from the checkpoint (loaded with
                  weights_only=True); their LeWM reference is replaced by our instance of the same released LeWM weights.
"""
import os
import sys
from pathlib import Path

import torch

EXT = Path(os.environ.get("ICSP_EXT", Path(__file__).resolve().parent.parent / "ext"))


def leflow_released(jepa, task, seed=0, batch_size=10, num_samples=64, flow_steps=16):
    sys.path.insert(0, str(EXT / "LeFlow"))
    from latent_planner import InverseDynamics, LatentPathFlow, LatentPlannerRuntime, LearnedLatentPathSolver
    p = torch.load(EXT / "ckpt" / "leflow" / task / "latent_planner.pt", map_location="cpu", weights_only=True)
    flow = LatentPathFlow(**p["arch"]["flow"]); flow.load_state_dict(p["flow_state_dict"])
    idm = InverseDynamics(**p["arch"]["inverse_dynamics"]); idm.load_state_dict(p["inverse_dynamics_state_dict"])
    rt = LatentPlannerRuntime(lewm=jepa, flow=flow, inverse_dynamics=idm, action_block=p.get("action_block", 1))
    rt = rt.to("cuda").eval()
    s = LearnedLatentPathSolver.__new__(LearnedLatentPathSolver)                # their solver, without its own loader
    s.checkpoint, s.batch_size, s.num_samples, s.flow_steps = "released", batch_size, num_samples, flow_steps
    s.score_mode, s.goal_weight, s.consistency_weight, s.smoothness_weight = "rollout_goal", 1.0, 0.0, 0.0
    s.device, s.history_size, s.model = torch.device("cuda"), 3, rt
    s.torch_gen = torch.Generator(device="cuda").manual_seed(seed)
    s.n_params = sum(v.numel() for v in flow.parameters()) + sum(v.numel() for v in idm.parameters())
    return s
