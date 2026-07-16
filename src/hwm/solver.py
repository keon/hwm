"""The HWM-specific planning layer.

The high-level solver plans latent macro-actions to the final goal.  The first
predicted latent is then passed, without decoding, to an ordinary low-level
stable-worldmodel solver as its goal embedding.
"""

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F


SubgoalFn = Callable[[dict, torch.Tensor], torch.Tensor]


class LatentGoalMSE(torch.nn.Module):
    """Latent MSE that accepts solver-expanded HWM subgoals.

    Stable-worldmodel solvers expand tensor values across their candidate axis.
    Consequently a subgoal injected before ``solve`` has shape ``(B, S, T, D)``,
    while a goal encoded inside ``ShootingCostEvaluator`` has ``(B, T, D)``.
    This objective intentionally supports both forms.
    """

    def __init__(
        self,
        pred_key: str = "predicted_emb",
        goal_key: str = "goal_emb",
        last_n: int | None = 1,
    ) -> None:
        super().__init__()
        if last_n is not None and last_n < 1:
            raise ValueError("last_n must be positive or None")
        self.pred_key = pred_key
        self.goal_key = goal_key
        self.last_n = last_n

    def forward(self, info: dict) -> torch.Tensor:
        prediction = info[self.pred_key][:, :, 1:]
        if self.last_n is not None:
            prediction = prediction[:, :, -self.last_n :]
        goal = info[self.goal_key]
        if goal.ndim == 3:
            goal = goal[:, -1].unsqueeze(1).unsqueeze(2)
        elif goal.ndim == 4:
            goal = goal[:, :, -1].unsqueeze(2)
        else:
            raise ValueError(
                f"goal embedding must be (B,T,D) or (B,S,T,D), got {goal.shape}"
            )
        return F.mse_loss(
            prediction,
            goal.expand_as(prediction).detach(),
            reduction="none",
        ).sum(dim=(-2, -1))


def _module_device_dtype(module: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    try:
        parameter = next(module.parameters())
    except StopIteration:
        return torch.device("cpu"), torch.float32
    return parameter.device, parameter.dtype


@torch.inference_mode()
def first_pldm_subgoal(
    model: torch.nn.Module,
    info: dict,
    macro_actions: torch.Tensor,
) -> torch.Tensor:
    """Roll out a PLDM-style model and return its first predicted latent.

    Args:
        model: A stable-worldmodel ``Dynamics`` with ``rollout``.
        info: Unexpanded environment batch, with shape ``(B, T, ...)`` values.
        macro_actions: Optimized high-level actions, ``(B, H, Z)``.

    Returns:
        The first high-level prediction with shape ``(B, D)``.
    """
    if "pixels" not in info:
        raise KeyError("PLDM subgoal extraction requires info['pixels']")

    device, dtype = _module_device_dtype(model)
    expanded = {}
    for key, value in info.items():
        if not torch.is_tensor(value):
            continue
        target_dtype = dtype if value.is_floating_point() else value.dtype
        expanded[key] = value.to(device=device, dtype=target_dtype).unsqueeze(1)

    actions = macro_actions.to(device=device, dtype=dtype).unsqueeze(1)
    output = model.rollout(expanded, actions)
    predictions = output["predicted_emb"]
    history = expanded["pixels"].shape[2]
    if predictions.shape[2] <= history:
        raise ValueError("High-level rollout did not produce a next-state latent")
    return predictions[:, 0, history].detach()


class HierarchicalSolver:
    """Compose two stable-worldmodel solvers into top-down hierarchical MPC.

    The class satisfies stable-worldmodel's ``Solver`` protocol, so it can be
    passed directly to ``WorldModelPolicy``.  Both world models must use the
    same latent space; in HWM this is achieved by sharing the encoder.
    """

    def __init__(
        self,
        *,
        high_solver: Any,
        low_solver: Any,
        high_model: torch.nn.Module,
        high_config: Any,
        macro_dim: int,
        macro_bounds: tuple[float, float] = (-1.0, 1.0),
        subgoal_fn: SubgoalFn | None = None,
    ) -> None:
        if macro_dim < 1:
            raise ValueError("macro_dim must be positive")
        if macro_bounds[0] >= macro_bounds[1]:
            raise ValueError("macro_bounds must be ordered")

        self.high_solver = high_solver
        self.low_solver = low_solver
        self.high_model = high_model
        self.high_config = high_config
        self.macro_dim = macro_dim
        self.macro_bounds = macro_bounds
        self.subgoal_fn = subgoal_fn or (
            lambda info, actions: first_pldm_subgoal(high_model, info, actions)
        )

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        self.low_solver.configure(
            action_space=action_space,
            n_envs=n_envs,
            config=config,
        )
        low, high = self.macro_bounds
        macro_space = gym.spaces.Box(
            low=np.full((n_envs, self.macro_dim), low, dtype=np.float32),
            high=np.full((n_envs, self.macro_dim), high, dtype=np.float32),
        )
        self.high_solver.configure(
            action_space=macro_space,
            n_envs=n_envs,
            config=self.high_config,
        )
        self._n_envs = n_envs

    @property
    def n_envs(self) -> int:
        return self.low_solver.n_envs

    @property
    def action_dim(self) -> int:
        return self.low_solver.action_dim

    @property
    def horizon(self) -> int:
        return self.low_solver.horizon

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    @torch.inference_mode()
    def solve(
        self,
        info_dict: dict,
        init_action: torch.Tensor | None = None,
    ) -> dict:
        high = self.high_solver.solve(dict(info_dict))
        subgoal = self.subgoal_fn(info_dict, high["actions"])
        if subgoal.ndim != 2:
            raise ValueError(
                f"subgoal_fn must return (B, D), received {tuple(subgoal.shape)}"
            )

        low_info = dict(info_dict)
        low_info["goal_emb"] = subgoal.unsqueeze(1)
        output = self.low_solver.solve(low_info, init_action=init_action)
        output["high_actions"] = high["actions"]
        output["subgoal_emb"] = subgoal.cpu()
        output["high"] = high
        return output
