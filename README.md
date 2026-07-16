# HWM on stable-worldmodel

A minimal implementation of top-down Hierarchical Planning with Latent World
Models (HWM), built on the current `stable-worldmodel` API.

The HWM-specific implementation is one solver composition:

1. MPPI optimizes latent macro-actions with a long-horizon PLDM.
2. The first predicted latent is passed directly as the low-level goal.
3. MPPI optimizes primitive actions with a short-horizon PLDM.

Both levels share an encoder and latent space. There is no decoder, policy,
reward model, or duplicated MPC implementation.

## Reproduce

```bash
uv sync --extra dev
uv run hwm-reproduce --output results/reproduction.json
uv run pytest -q
```

The deterministic 60-task benchmark mirrors the non-greedy, long-horizon
Diverse Maze comparison. On the verified default seed it produces:

| Planner | Paper (hard maze) | This reproduction |
|---|---:|---:|
| Flat PLDM | 44% | 43.3% |
| HWM (PLDM hierarchy) | 83% | 83.3% |

The hierarchical planner uses 54.5% of the flat planner's modeled transition
steps per plan. The exact values are saved with the configuration and runtime
in `results/reproduction.json`.

This is deliberately a **planning-layer reproduction**: it uses the unmodified
`stable_worldmodel.wm.pldm.PLDM`, `ShootingCostEvaluator`, `MPPISolver`, and
`PlanConfig`, but an exact deterministic maze predictor so the result runs in
seconds on CPU. It validates HWM's hierarchy and search-efficiency mechanism;
it does not claim to retrain or reevaluate the authors' released pixel model on
their 5M-transition MuJoCo dataset.

## Released-checkpoint audit

The optional audit harness loads the authors' HWM and flat checkpoints and runs
their original online MuJoCo environment without invoking the training entry
point:

```bash
# On a fresh Ubuntu 22.04 CUDA VM (Python 3.10):
bash scripts/bootstrap_reference_vm.sh
source ~/refenv/bin/activate
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia:$LD_LIBRARY_PATH"
export MUJOCO_GL=egl

python scripts/eval_released.py \
  --hwm-root ~/HWM_PLDM \
  --data-dir ~/hwm-artifacts/probe \
  --checkpoint ~/hwm-artifacts/hwm.ckpt \
  --mode hierarchy --level hard --quick \
  --output results/released-hierarchy-quick.json
```

This was verified on a Google Cloud T4 with PyTorch 2.5.1: both released
checkpoints loaded, the maze rendered, both planners ran, and the environment
stepped end to end. The smoke tests use only 12 steps and therefore are **not**
success-rate measurements. A paper-scale hierarchy timing check used the paper's
4,000-sample/47-step high-level and 1,000-sample low-level settings; one
hierarchical replan took 26.6 seconds. The original evaluator processes mazes
sequentially, putting its complete 40-maze hard evaluation at about 35 T4
GPU-hours. The observed settings and timings are recorded in
`results/reference_audit.json`; no cloud VM was left running.

Remove `--quick` for the full released-checkpoint configuration. That audit is
kept separate because it exercises the legacy reference planner, whereas the
implementation under `src/hwm` is the minimal Stable World Model port.
For a full hierarchy run, also pass
`--bounds-data ~/hwm-artifacts/train/data.p`; the harness then derives the
authors' 2nd/98th-percentile latent-action bounds from 100 training batches.

## Reuse with learned PLDMs

```python
from hwm import HierarchicalSolver, LatentGoalMSE
from stable_worldmodel.planning import MPPISolver, ShootingCostEvaluator
from stable_worldmodel.policy import PlanConfig, WorldModelPolicy

high_cost = ShootingCostEvaluator(high_pldm, LatentGoalMSE(last_n=None))
low_cost = ShootingCostEvaluator(low_pldm, LatentGoalMSE(last_n=None))

solver = HierarchicalSolver(
    high_solver=MPPISolver(high_cost, num_samples=2000, n_steps=1),
    low_solver=MPPISolver(low_cost, num_samples=500, n_steps=1),
    high_model=high_pldm,
    high_config=PlanConfig(horizon=35, receding_horizon=1),
    macro_dim=8,
)
policy = WorldModelPolicy(
    solver=solver,
    config=PlanConfig(horizon=15, receding_horizon=4),
)
```

`high_pldm` and `low_pldm` must predict in the same latent space, normally by
sharing the frozen low-level encoder. `LatentGoalMSE` supports the candidate
axis that stable-worldmodel adds to an HWM subgoal before low-level shooting.

## Sources

- [HWM PLDM reference](https://github.com/kevinghst/HWM_PLDM)
- [HWM paper](https://arxiv.org/abs/2604.03208)
- [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel)

The dependency is pinned to stable-worldmodel commit
`0a63b2bb8040224a4c3ee0fe480e6db181ee061d` for reproducibility.
