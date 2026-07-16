from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from hwm.solver import HierarchicalSolver, LatentGoalMSE, first_pldm_subgoal


@dataclass(frozen=True)
class Config:
    horizon: int
    action_block: int = 1


class StubSolver:
    def __init__(self, actions):
        self.actions = torch.as_tensor(actions, dtype=torch.float32)
        self.seen = None

    def configure(self, *, action_space, n_envs, config):
        self.space = action_space
        self._n_envs = n_envs
        self.config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def action_dim(self):
        return self._action_dim

    @property
    def horizon(self):
        return self.config.horizon

    def solve(self, info, init_action=None):
        self.seen = (info, init_action)
        return {"actions": self.actions.clone()}


class AdditiveDynamics(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def rollout(self, info, actions):
        current = info["pixels"][:, :, -1]
        predicted = [current]
        for action in actions.unbind(dim=2):
            current = current + action[..., : current.shape[-1]]
            predicted.append(current)
        info["predicted_emb"] = torch.stack(predicted, dim=2)
        return info


def test_first_pldm_subgoal_uses_first_high_level_prediction():
    model = AdditiveDynamics()
    info = {"pixels": torch.tensor([[[1.0, 2.0]]])}
    actions = torch.tensor([[[3.0, 4.0], [9.0, 9.0]]])

    subgoal = first_pldm_subgoal(model, info, actions)

    torch.testing.assert_close(subgoal, torch.tensor([[4.0, 6.0]]))


def test_hierarchy_passes_latent_subgoal_to_low_solver():
    high_actions = [[[0.5, -0.25], [1.0, 1.0]]]
    low_actions = [[[0.1, 0.2], [0.3, 0.4]]]
    high = StubSolver(high_actions)
    low = StubSolver(low_actions)
    model = AdditiveDynamics()
    solver = HierarchicalSolver(
        high_solver=high,
        low_solver=low,
        high_model=model,
        high_config=Config(horizon=2),
        macro_dim=2,
    )
    action_space = gym.spaces.Box(
        low=-np.ones((1, 2), dtype=np.float32),
        high=np.ones((1, 2), dtype=np.float32),
    )
    solver.configure(
        action_space=action_space,
        n_envs=1,
        config=Config(horizon=2),
    )
    info = {"pixels": torch.tensor([[[1.0, 2.0]]])}

    output = solver.solve(info)

    torch.testing.assert_close(low.seen[0]["goal_emb"], torch.tensor([[[1.5, 1.75]]]))
    torch.testing.assert_close(output["actions"], torch.tensor(low_actions))
    assert high.space.shape == (1, 2)
    assert solver.horizon == 2


def test_invalid_subgoal_shape_is_rejected():
    high = StubSolver([[[0.0, 0.0]]])
    low = StubSolver([[[0.0, 0.0]]])
    solver = HierarchicalSolver(
        high_solver=high,
        low_solver=low,
        high_model=AdditiveDynamics(),
        high_config=Config(horizon=1),
        macro_dim=2,
        subgoal_fn=lambda _info, _actions: torch.zeros(1, 1, 2),
    )
    action_space = gym.spaces.Box(
        low=-np.ones((1, 2), dtype=np.float32),
        high=np.ones((1, 2), dtype=np.float32),
    )
    solver.configure(
        action_space=action_space,
        n_envs=1,
        config=Config(horizon=1),
    )

    try:
        solver.solve({"pixels": torch.zeros(1, 1, 2)})
    except ValueError as error:
        assert "(B, D)" in str(error)
    else:
        raise AssertionError("invalid subgoal shape was accepted")


def test_latent_goal_mse_accepts_expanded_and_unexpanded_goals():
    prediction = torch.tensor(
        [
            [
                [[0.0, 0.0], [2.0, 3.0], [3.0, 4.0]],
                [[0.0, 0.0], [4.0, 5.0], [6.0, 7.0]],
            ]
        ]
    )
    goal = torch.tensor([[[1.0, 1.0]]])
    expanded = goal.unsqueeze(1).expand(1, 2, 1, 2)
    objective = LatentGoalMSE()

    expected = torch.tensor([[13.0, 61.0]])
    torch.testing.assert_close(
        objective({"predicted_emb": prediction, "goal_emb": goal}), expected
    )
    torch.testing.assert_close(
        objective({"predicted_emb": prediction, "goal_emb": expanded}), expected
    )

    all_steps = LatentGoalMSE(last_n=None)
    torch.testing.assert_close(
        all_steps({"predicted_emb": prediction, "goal_emb": goal}),
        torch.tensor([[18.0, 86.0]]),
    )
