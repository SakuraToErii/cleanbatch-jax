"""Atomic NumPy policy checkpoints with JSON configuration metadata."""

import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from zipfile import BadZipFile

import jax
import numpy as np
from jax import Array, Device

from rl.config import ConfigValue
from rl.jax_utils import ObsNormState, Weights


type ActorShapes = Mapping[str, Array | np.ndarray | jax.ShapeDtypeStruct | tuple[int, ...]]


class CheckpointData(NamedTuple):
    config: dict[str, ConfigValue]
    actor: Weights
    obs_norm: ObsNormState | None


def save_checkpoint(
    path: str | Path,
    config_dict: Mapping[str, ConfigValue],
    actor_weights: Mapping[str, Array | np.ndarray],
    *,
    obs_norm_state: ObsNormState | None = None,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "config_json": np.asarray(json.dumps(dict(config_dict), allow_nan=False)),
        **{f"actor__{name}": np.asarray(weight) for name, weight in actor_weights.items()},
        **{f"obs_norm__{name}": values for name, values in (obs_norm_state or {}).items()},
    }
    with TemporaryDirectory(dir=checkpoint_path.parent) as temporary_directory:
        pending_path = Path(temporary_directory) / "checkpoint.npz"
        np.savez(pending_path, allow_pickle=False, **arrays)
        pending_path.replace(checkpoint_path)


def load_checkpoint(
    path: str | Path,
    device: Device,
    *,
    expected_actor: ActorShapes | None = None,
) -> CheckpointData:
    try:
        with np.load(path, allow_pickle=False) as archive:
            names = archive.files
            if (
                len(names) != len(set(names))
                or "config_json" not in names
                or any(name != "config_json" and not name.startswith(("actor__", "obs_norm__")) for name in names)
            ):
                raise ValueError("unexpected or missing checkpoint keys")
            config = json.loads(archive["config_json"].item())
            if not isinstance(config, dict) or any(
                value is not None and type(value) not in (str, bool, int, float) for value in config.values()
            ):
                raise ValueError("expected a flat checkpoint configuration")
            actor = {name.removeprefix("actor__"): archive[name] for name in names if name.startswith("actor__")}
            obs_norm = {
                name.removeprefix("obs_norm__"): archive[name] for name in names if name.startswith("obs_norm__")
            }
    except (BadZipFile, KeyError, TypeError, ValueError, EOFError) as error:
        raise ValueError(f"Invalid checkpoint {path}: {error}") from error

    if not actor or "" in actor or "" in obs_norm:
        raise ValueError("Checkpoint requires named actor arrays")
    if expected_actor is not None:
        validate_actor_shapes(actor, expected_actor)
    if any(weight.dtype != np.float32 or not np.isfinite(weight).all() for weight in actor.values()):
        raise ValueError("Checkpoint actor weights must be finite FP32 arrays")
    if any(values.dtype.kind != "f" or not np.isfinite(values).all() for values in obs_norm.values()):
        raise ValueError("Checkpoint observation normalization must contain finite floating-point arrays")
    return CheckpointData(config, jax.device_put(actor, device), obs_norm or None)


def validate_actor_shapes(actor: ActorShapes, expected_actor: ActorShapes) -> None:
    if actor.keys() != expected_actor.keys():
        raise ValueError(f"Checkpoint actor keys differ from expected keys {sorted(expected_actor)}")
    for name, expected in expected_actor.items():
        shape = expected if isinstance(expected, tuple) else expected.shape
        if actor[name].shape != shape:
            raise ValueError(f"Checkpoint actor.{name} has shape {actor[name].shape}, expected {shape}")
