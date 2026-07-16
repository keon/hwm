"""Small, deterministic reproduction of HWM's long-horizon maze result.

It uses the unmodified stable-worldmodel PLDM container, shooting evaluator,
MPPI solver, and planning configuration.  Exact kinematics keep this script
focused on the planning abstraction rather than a costly representation run.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from torch import nn

warnings.filterwarnings("ignore", message="ale-py not found.*")

from stable_worldmodel.planning import MPPISolver, ShootingCostEvaluator  # noqa: E402
from stable_worldmodel.policy import PlanConfig  # noqa: E402
from stable_worldmodel.wm.pldm.pldm import PLDM  # noqa: E402

from hwm.solver import HierarchicalSolver, LatentGoalMSE  # noqa: E402


@dataclass(frozen=True)
class BenchmarkConfig:
    trials: int = 60
    max_steps: int = 48
    execute: int = 3
    step_size: float = 0.07
    goal_radius: float = 0.085
    flat_horizon: int = 12
    high_horizon: int = 4
    low_horizon: int = 6
    macro_stride: int = 6
    flat_samples: int = 1408
    high_samples: int = 1536
    low_samples: int = 512
    iterations: int = 3
    seed: int = 7


@dataclass(frozen=True)
class Result:
    success_rate: float
    successes: int
    trials: int
    mean_steps: float | None
    seconds: float
    model_steps_per_plan: int


class Maze:
    """Continuous point maze with a long wall that forces a non-greedy detour."""

    def __init__(self, step_size: float) -> None:
        self.step_size = step_size
        self.walls = ((0.44, 0.56, 0.13, 0.87),)

    def transition(self, position: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        action = action.clamp(-1.0, 1.0)
        candidate = (position + self.step_size * action).clamp(0.03, 0.97)
        blocked = torch.zeros(
            candidate.shape[:-1], dtype=torch.bool, device=candidate.device
        )
        x, y = candidate.unbind(dim=-1)
        for x0, x1, y0, y1 in self.walls:
            blocked |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        return torch.where(blocked.unsqueeze(-1), position, candidate)


class CoordinateEncoder(nn.Module):
    """HuggingFace-shaped identity encoder used by stable-worldmodel PLDM."""

    def forward(self, pixels: torch.Tensor, **_: object) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=pixels.unsqueeze(1))


class MazePredictor(nn.Module):
    def __init__(self, maze: Maze, phases: int = 1, repeats: int = 1) -> None:
        super().__init__()
        self.maze = maze
        self.phases = phases
        self.repeats = repeats
        self.num_frames = 1
        self.register_parameter(
            "anchor", nn.Parameter(torch.zeros(()), requires_grad=False)
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        output = state
        chunks = action.split(2, dim=-1)
        if len(chunks) != self.phases:
            raise ValueError(f"expected {self.phases * 2} action values")
        for chunk in chunks:
            for _ in range(self.repeats):
                output = self.maze.transition(output, chunk)
        return output


def make_pldm(maze: Maze, *, macro_stride: int = 1) -> PLDM:
    phases = 1 if macro_stride == 1 else 2
    repeats = 1 if macro_stride == 1 else macro_stride // phases
    return PLDM(
        encoder=CoordinateEncoder(),
        predictor=MazePredictor(maze, phases=phases, repeats=repeats),
        action_encoder=nn.Identity(),
    )


def make_solver(
    model: PLDM,
    *,
    samples: int,
    iterations: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> MPPISolver:
    cost = ShootingCostEvaluator(model, LatentGoalMSE(last_n=None))
    return MPPISolver(
        cost=cost,
        batch_size=batch_size,
        num_samples=samples,
        var_scale=1.0,
        n_steps=iterations,
        topk=max(32, samples // 8),
        temperature=0.04,
        device=device,
        seed=seed,
    )


def trial_batch(
    cfg: BenchmarkConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(cfg.seed)
    start_y = 0.34 + 0.32 * torch.rand(cfg.trials, generator=generator)
    goal_y = 0.34 + 0.32 * torch.rand(cfg.trials, generator=generator)
    starts = torch.stack((torch.full_like(start_y, 0.18), start_y), dim=-1)
    goals = torch.stack((torch.full_like(goal_y, 0.84), goal_y), dim=-1)
    return starts.to(device), goals.to(device)


def info_dict(position: torch.Tensor, goal: torch.Tensor) -> dict[str, torch.Tensor]:
    batch = position.shape[0]
    return {
        "pixels": position.unsqueeze(1),
        "goal": goal.unsqueeze(1),
        "action": torch.zeros(batch, 1, 2, device=position.device),
    }


def evaluate(
    solver: object,
    config: PlanConfig,
    maze: Maze,
    cfg: BenchmarkConfig,
    starts: torch.Tensor,
    goals: torch.Tensor,
    model_steps_per_plan: int,
) -> Result:
    n = starts.shape[0]
    action_space = gym.spaces.Box(
        low=-np.ones((n, 2), dtype=np.float32),
        high=np.ones((n, 2), dtype=np.float32),
    )
    solver.configure(action_space=action_space, n_envs=n, config=config)
    position = starts.clone()
    done = torch.zeros(n, dtype=torch.bool, device=position.device)
    steps = torch.full((n,), cfg.max_steps, dtype=torch.int64, device=position.device)
    started = time.perf_counter()

    for step in range(0, cfg.max_steps, cfg.execute):
        with contextlib.redirect_stdout(io.StringIO()):
            plan = solver.solve(info_dict(position, goals))["actions"].to(
                position.device
            )
        for offset, action in enumerate(plan[:, : cfg.execute].unbind(dim=1)):
            position = torch.where(
                done.unsqueeze(-1), position, maze.transition(position, action)
            )
            reached = (~done) & (
                torch.linalg.vector_norm(position - goals, dim=-1) < cfg.goal_radius
            )
            steps[reached] = step + offset + 1
            done |= reached
        if done.all():
            break

    elapsed = time.perf_counter() - started
    successful_steps = steps[done].float()
    return Result(
        success_rate=done.float().mean().item(),
        successes=int(done.sum().item()),
        trials=n,
        mean_steps=successful_steps.mean().item() if done.any() else None,
        seconds=elapsed,
        model_steps_per_plan=model_steps_per_plan,
    )


def run(cfg: BenchmarkConfig, device: str = "auto") -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    torch.manual_seed(cfg.seed)
    maze = Maze(cfg.step_size)
    shared_encoder = CoordinateEncoder()
    low_model = make_pldm(maze).to(torch_device)
    high_model = make_pldm(maze, macro_stride=cfg.macro_stride).to(torch_device)
    low_model.encoder = high_model.encoder = shared_encoder
    starts, goals = trial_batch(cfg, torch_device)

    flat = make_solver(
        low_model,
        samples=cfg.flat_samples,
        iterations=cfg.iterations,
        batch_size=cfg.trials,
        seed=cfg.seed,
        device=torch_device,
    )
    flat_cfg = PlanConfig(horizon=cfg.flat_horizon, receding_horizon=cfg.execute)
    flat_result = evaluate(
        flat,
        flat_cfg,
        maze,
        cfg,
        starts,
        goals,
        cfg.flat_samples * cfg.iterations * cfg.flat_horizon,
    )

    high = make_solver(
        high_model,
        samples=cfg.high_samples,
        iterations=cfg.iterations,
        batch_size=cfg.trials,
        seed=cfg.seed + 1,
        device=torch_device,
    )
    low = make_solver(
        low_model,
        samples=cfg.low_samples,
        iterations=cfg.iterations,
        batch_size=cfg.trials,
        seed=cfg.seed + 2,
        device=torch_device,
    )
    hierarchical = HierarchicalSolver(
        high_solver=high,
        low_solver=low,
        high_model=high_model,
        high_config=PlanConfig(horizon=cfg.high_horizon, receding_horizon=1),
        macro_dim=4,
    )
    hierarchy_result = evaluate(
        hierarchical,
        PlanConfig(horizon=cfg.low_horizon, receding_horizon=cfg.execute),
        maze,
        cfg,
        starts,
        goals,
        cfg.iterations
        * (cfg.high_samples * cfg.high_horizon + cfg.low_samples * cfg.low_horizon),
    )

    reference = {"flat": 0.44, "hierarchical": 0.83}
    return {
        "device": str(torch_device),
        "config": asdict(cfg),
        "paper_reference": reference,
        "flat": asdict(flat_result),
        "hierarchical": asdict(hierarchy_result),
        "absolute_error_from_paper": {
            "flat": abs(flat_result.success_rate - reference["flat"]),
            "hierarchical": abs(
                hierarchy_result.success_rate - reference["hierarchical"]
            ),
        },
        "success_rate_gain": hierarchy_result.success_rate - flat_result.success_rate,
        "planning_model_step_ratio": (
            hierarchy_result.model_steps_per_plan / flat_result.model_steps_per_plan
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "cuda", "mps")
    )
    parser.add_argument("--trials", type=int, default=BenchmarkConfig.trials)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = BenchmarkConfig(
        trials=args.trials,
        flat_samples=256 if args.quick else BenchmarkConfig.flat_samples,
        high_samples=256 if args.quick else BenchmarkConfig.high_samples,
        low_samples=128 if args.quick else BenchmarkConfig.low_samples,
        iterations=1 if args.quick else BenchmarkConfig.iterations,
        max_steps=12 if args.quick else BenchmarkConfig.max_steps,
    )
    result = run(cfg, args.device)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
