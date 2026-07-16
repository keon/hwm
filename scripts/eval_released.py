#!/usr/bin/env python3
"""Evaluate the released HWM/flat checkpoints with the authors' maze runtime.

This is an independent audit harness for the original checkpoints.  The small
implementation in ``src/hwm`` does not depend on the legacy HWM repository;
this script deliberately does, so checkpoint compatibility and the reported
MuJoCo task can be checked without invoking the original training pipeline.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _load_reference(hwm_root: Path) -> dict[str, Any]:
    sys.path.insert(0, str(hwm_root))

    from pldm.configs import omegaconf_parse_files_vals
    from pldm.data.utils import normalize_collate_fn
    from pldm.evaluation.evaluator import Evaluator
    from pldm.logger import Logger
    from pldm.models.hjepa import HJEPA
    from pldm.planning.d4rl.hmpc import HierarchicalD4RLMPCEvaluator
    from pldm.planning.d4rl.mpc import MazeMPCEvaluator
    from pldm.train import TrainConfig, seed_everything
    from pldm_envs.diverse_maze.utils import PixelMapper
    from pldm_envs.diverse_maze.d4rl import D4RLDataset
    from pldm_envs.utils.normalizer import (
        Normalizer,
        STATS,
        compute_l2_latent_bounds,
    )

    return {
        "omegaconf_parse_files_vals": omegaconf_parse_files_vals,
        "normalize_collate_fn": normalize_collate_fn,
        "Evaluator": Evaluator,
        "Logger": Logger,
        "HJEPA": HJEPA,
        "HierarchicalD4RLMPCEvaluator": HierarchicalD4RLMPCEvaluator,
        "MazeMPCEvaluator": MazeMPCEvaluator,
        "TrainConfig": TrainConfig,
        "seed_everything": seed_everything,
        "PixelMapper": PixelMapper,
        "D4RLDataset": D4RLDataset,
        "Normalizer": Normalizer,
        "STATS": STATS,
        "compute_l2_latent_bounds": compute_l2_latent_bounds,
    }


def _normalizer(ref: dict[str, Any], env_name: str) -> tuple[Any, Any]:
    pixel_mapper = ref["PixelMapper"](env_name=env_name)
    stats = ref["STATS"][env_name]
    normalizer = ref["Normalizer"](
        **{name: value.clone() for name, value in stats.items()},
        image_based=True,
        pixel_mapper=pixel_mapper,
    )
    return normalizer, pixel_mapper


def _load_model(ref: dict[str, Any], cfg: Any, checkpoint: Path, normalizer: Any):
    model = ref["HJEPA"](
        cfg.hjepa,
        input_dim=(3, cfg.data.d4rl_config.img_size, cfg.data.d4rl_config.img_size),
        normalizer=normalizer,
        ppos_dim=0,
        pvel_dim=2,
        loc_dim=2,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {
        key.replace("_orig_mod.", ""): value
        for key, value in payload["model_state_dict"].items()
    }
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"unexpected checkpoint keys: {incompatible.unexpected_keys}"
        )
    invalid_missing = [
        key for key in incompatible.missing_keys if ".posterior_model." not in key
    ]
    if invalid_missing:
        raise RuntimeError(f"missing planning checkpoint keys: {invalid_missing}")
    return model.cuda().eval(), incompatible.missing_keys


def _latent_bounds(
    ref: dict[str, Any],
    cfg: Any,
    model: Any,
    normalizer: Any,
    data_path: Path,
) -> dict[str, Any]:
    data_cfg = dataclasses.replace(
        cfg.data.d4rl_config,
        path=str(data_path),
        images_path=None,
        batch_size=128,
        num_workers=0,
        train_l1=False,
    )
    dataset = ref["D4RLDataset"](data_cfg, load_l1=False)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=data_cfg.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        collate_fn=ref["normalize_collate_fn"](normalizer),
    )
    return ref["compute_l2_latent_bounds"](
        model=model,
        dataset=loader,
        normalizer=normalizer,
        config=cfg,
        percentile=cfg.eval_cfg.l2_latent_bounds_percentile,
        device="cuda",
        max_batches=100,
    )


def _merged_planner(ref: dict[str, Any], base: Any, override: Any) -> Any:
    return ref["Evaluator"]._merge_dataclass_overrides(base, override)


def _planning_config(
    ref: dict[str, Any],
    cfg: Any,
    *,
    mode: str,
    data_dir: Path,
    level: str,
    n_envs: int | None,
    n_steps: int | None,
    quick: bool,
) -> Any:
    base = (
        cfg.eval_cfg.h_d4rl_planning
        if mode == "hierarchy"
        else cfg.eval_cfg.d4rl_planning
    )
    level_cfg = getattr(base, level)
    envs = n_envs or (2 if quick else level_cfg.n_envs)
    steps = n_steps or (12 if quick else level_cfg.n_steps)

    level1 = _merged_planner(ref, base.level1, level_cfg.level1)
    quick_level1_horizon = 3 if mode == "hierarchy" else base.replan_every
    level1 = dataclasses.replace(
        level1,
        max_plan_length=(quick_level1_horizon if quick else level_cfg.max_plan_length),
    )
    changes: dict[str, Any] = {
        "level": level,
        "levels": level,
        "n_envs": envs,
        "n_envs_batch_size": min(envs, base.n_envs_batch_size),
        "n_steps": steps,
        "level1": level1,
        "visualize_planning": False,
        "data_path": str(data_dir),
        "set_start_target_path": str(data_dir / f"starts_targets_{_LEVELS[level]}.pt"),
    }

    updated_level = dataclasses.replace(
        level_cfg,
        n_envs=envs,
        n_steps=steps,
        max_plan_length=level1.max_plan_length,
        set_start_target_path=changes["set_start_target_path"],
    )
    changes[level] = updated_level

    if mode == "hierarchy":
        level2 = _merged_planner(ref, base.level2, level_cfg.level2)
        level2 = dataclasses.replace(
            level2,
            max_plan_length=(3 if quick else level_cfg.max_plan_length_l2),
        )
        if quick:
            level1 = dataclasses.replace(
                level1,
                mppi=dataclasses.replace(level1.mppi, num_samples=32),
            )
            level2 = dataclasses.replace(
                level2,
                mppi=dataclasses.replace(level2.mppi, num_samples=32),
            )
        changes.update(
            level1=level1,
            level2=level2,
            final_trans_steps=0 if quick else base.final_trans_steps,
        )
        changes[level] = dataclasses.replace(
            updated_level,
            max_plan_length=level1.max_plan_length,
            max_plan_length_l2=level2.max_plan_length,
            level1=level1,
            level2=level2,
        )
    elif quick:
        level1 = dataclasses.replace(
            level1,
            mppi=dataclasses.replace(level1.mppi, num_samples=32),
        )
        changes["level1"] = level1
        changes[level] = dataclasses.replace(updated_level, level1=level1)

    return dataclasses.replace(base, **changes)


def _clean(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _clean(dataclasses.asdict(value))
    if hasattr(value, "_asdict"):
        return _clean(value._asdict())
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


_LEVELS = {"easy": "5_8", "medium": "9_12", "hard": "13_16"}


def run(args: argparse.Namespace) -> dict[str, Any]:
    ref = _load_reference(args.hwm_root)
    config_name = (
        "large_diverse_25maps_l2.yaml"
        if args.mode == "hierarchy"
        else "large_diverse_25maps.yaml"
    )
    config_path = args.hwm_root / "pldm/configs/diverse_maze/icml" / config_name
    cfg = ref["omegaconf_parse_files_vals"](
        ref["TrainConfig"],
        [str(config_path)],
        [
            f"root_path={args.hwm_root}",
            "wandb=false",
            "compile_model=false",
            "quick_debug=false",
        ],
    )
    ref["seed_everything"](cfg.seed)
    normalizer, pixel_mapper = _normalizer(ref, cfg.env_name)
    model, missing_keys = _load_model(ref, cfg, args.checkpoint, normalizer)
    bounds = None
    if args.mode == "hierarchy" and not args.quick:
        if args.bounds_data is None:
            raise ValueError("full hierarchy evaluation requires --bounds-data")
        bounds = _latent_bounds(
            ref,
            cfg,
            model,
            normalizer,
            args.bounds_data,
        )
    planning = _planning_config(
        ref,
        cfg,
        mode=args.mode,
        data_dir=args.data_dir,
        level=args.level,
        n_envs=args.envs,
        n_steps=args.steps,
        quick=args.quick,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ref["Logger"].run().initialize(
        output_path=str(args.output.parent),
        wandb_enabled=False,
        config={"mode": args.mode, "checkpoint": str(args.checkpoint)},
    )
    evaluator_type = (
        ref["HierarchicalD4RLMPCEvaluator"]
        if args.mode == "hierarchy"
        else ref["MazeMPCEvaluator"]
    )
    kwargs = {
        "config": planning,
        "normalizer": normalizer,
        "model": model,
        "pixel_mapper": pixel_mapper,
        "prober": None,
        "prefix": f"released_{args.mode}_{args.level}",
        "quick_debug": args.quick,
        "l2_use_latent_mean_std": False,
    }
    if args.mode == "hierarchy":
        kwargs["prober_l2"] = None

    started = time.time()
    evaluator = evaluator_type(**kwargs)
    try:
        _data, report = evaluator.evaluate()
    finally:
        evaluator.close()

    result = {
        "mode": args.mode,
        "level": args.level,
        "checkpoint": str(args.checkpoint),
        "tolerated_posterior_keys": missing_keys,
        "latent_bounds": _clean(bounds),
        "elapsed_seconds": time.time() - started,
        "quick": args.quick,
        "planning": {
            "n_envs": planning.n_envs,
            "n_steps": planning.n_steps,
            "replan_every": planning.replan_every,
            "level1_horizon": planning.level1.max_plan_length,
            "level1_samples": planning.level1.mppi.num_samples,
            **(
                {
                    "level2_horizon": planning.level2.max_plan_length,
                    "level2_samples": planning.level2.mppi.num_samples,
                }
                if args.mode == "hierarchy"
                else {}
            ),
        },
        "report": _clean(report),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hwm-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bounds-data", type=Path)
    parser.add_argument("--mode", choices=("hierarchy", "flat"), required=True)
    parser.add_argument("--level", choices=tuple(_LEVELS), default="hard")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
