"""Read flat offline transitions, compact OGBench logs and state-only demonstrations."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

type Matrix = NDArray[np.float32]
type Flags = NDArray[np.bool_]
type Offsets = NDArray[np.int64]


@dataclass(frozen=True, kw_only=True)
class OfflineDataset:
    observations: Matrix
    actions: Matrix
    next_observations: Matrix
    episode_offsets: Offsets
    terminated: Flags | None
    truncated: Flags | None
    rewards: NDArray[np.float32] | None

    def transition_hash(self) -> str:
        """Bind labels to the ordered training rows, independent of the reward column."""
        digest = hashlib.sha256()
        for array in (
            self.observations, self.actions, self.next_observations, self.episode_offsets,
            self.terminated, self.truncated,
        ):
            if array is None:
                digest.update(b"none")
            else:
                digest.update(f"{array.dtype.str}:{array.shape}".encode())
                digest.update(np.ascontiguousarray(array))
        return digest.hexdigest()


def file_hash(path: str | Path) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def matrix(archive: NpzFile, name: str) -> Matrix:
    if name not in archive:
        raise ValueError(f"Missing {name} in dataset")
    values = np.asarray(archive[name], dtype=np.float32)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return values


def flags(archive: NpzFile, name: str, count: int) -> Flags:
    values = archive[name]
    if values.shape != (count,) or not np.isin(values, (0, 1)).all():
        raise ValueError(f"Expected one binary {name} flag per row")
    return values.astype(np.bool_, copy=False)


def offsets(values: np.ndarray, count: int) -> Offsets:
    if (
        values.ndim != 1 or len(values) < 2 or not np.issubdtype(values.dtype, np.integer)
        or values[0] != 0 or values[-1] != count or np.any(values[1:] <= values[:-1])
    ):
        raise ValueError("Offsets must partition the rows into nonempty episodes")
    return values.astype(np.int64, copy=False)


def reward_vector(values: np.ndarray, count: int) -> NDArray[np.float32]:
    rewards = np.asarray(values, dtype=np.float32)
    if rewards.shape != (count,) or not np.isfinite(rewards).all():
        raise ValueError("Expected one finite reward per transition")
    return rewards


def ogbench_final_rows(archive: NpzFile, count: int) -> Flags:
    """Mark final observations in raw and compact OGBench recordings."""
    if "terminals" not in archive or "terminated" in archive or "truncated" in archive:
        raise ValueError("OGBench logs require terminals marking final observations")
    final_rows = flags(archive, "terminals", count)
    if "valids" in archive:
        # The compact API also marks the penultimate row as terminal.
        invalid = ~flags(archive, "valids", count)
        if np.any(invalid & ~final_rows) or np.any(final_rows[:-1] & ~invalid[:-1] & ~invalid[1:]):
            raise ValueError("Compact valids and terminals disagree on episode boundaries")
        final_rows = invalid
    final_rows[-1] = True
    return final_rows


def load_dataset(path: str | Path, *, reward_path: str | Path | None = None) -> OfflineDataset:
    """Read explicit transitions or OGBench logs with separate recording boundaries."""
    with np.load(path, allow_pickle=False) as archive:
        observations = matrix(archive, "observations")
        actions = matrix(archive, "actions")
        count = len(observations)
        if len(actions) != count:
            raise ValueError("Expected one action per observation")
        terminated = flags(archive, "terminated", count) if "terminated" in archive else None
        truncated = flags(archive, "truncated", count) if "truncated" in archive else None
        rewards = reward_vector(archive["rewards"], count) if "rewards" in archive else None
        if "next_observations" in archive:
            if "valids" in archive and not flags(archive, "valids", count).all():
                raise ValueError("Supply explicit pairs only for valid transitions")
            successors = matrix(archive, "next_observations")
            if successors.shape != observations.shape:
                raise ValueError("Observation and successor shapes differ")
            ends = np.zeros(count, dtype=np.bool_)
            for boundary in (terminated, truncated):
                if boundary is not None:
                    ends |= boundary
            if "terminals" in archive:
                ends |= flags(archive, "terminals", count)
            ends[-1] = True
            if "episode_offsets" in archive:
                boundaries = offsets(archive["episode_offsets"], count)
                if not np.isin(np.flatnonzero(ends) + 1, boundaries).all():
                    raise ValueError("Episode offsets cross a terminal or truncated transition")
            else:
                boundaries = np.r_[0, np.flatnonzero(ends) + 1]
        else:
            final_rows = ogbench_final_rows(archive, count)
            valid = ~final_rows[:-1]
            if not valid.any():
                raise ValueError("No within-episode transitions in compact log")
            successors = observations[1:][valid]
            observations = observations[:-1][valid]
            actions = actions[:-1][valid]
            if rewards is not None:
                rewards = rewards[:-1][valid]
            ends = final_rows[1:][valid]
            boundaries = np.r_[0, np.flatnonzero(ends) + 1]

    dataset = OfflineDataset(
        observations=observations, actions=actions, next_observations=successors,
        episode_offsets=boundaries, terminated=terminated, truncated=truncated, rewards=rewards,
    )
    if reward_path is None:
        return dataset
    with np.load(reward_path, allow_pickle=False) as labels:
        if not {"transition_hash", "dataset_hash", "rewards"}.issubset(labels.files):
            raise ValueError("Expected rewards and both dataset and transition hashes")
        if labels["transition_hash"].item() != dataset.transition_hash():
            raise ValueError("Reward labels do not match the dataset or transition order")
        if labels["dataset_hash"].item() != file_hash(path):
            raise ValueError("Labels were generated from a different dataset file")
        return replace(dataset, rewards=reward_vector(labels["rewards"], len(observations)))


def load_expert_transitions(path: str | Path) -> Matrix:
    """Return [s, s'] pairs from OGBench demos, packed trajectories or explicit pairs."""
    with np.load(path, allow_pickle=False) as archive:
        if "split" in archive and archive["split"].item() != "train":
            raise ValueError("Expert demonstrations must come from the training split")
        if "states" in archive:
            states = matrix(archive, "states")
            boundaries = offsets(archive["trajectory_offsets"], len(states))
        elif "next_observations" in archive:
            current = matrix(archive, "observations")
            following = matrix(archive, "next_observations")
            if current.shape != following.shape:
                raise ValueError("Expert observation and successor shapes differ")
            valid = np.ones(len(current), dtype=np.bool_)
            for name in ("valids", "success"):
                if name in archive:
                    valid &= flags(archive, name, len(current))
            if not valid.any():
                raise ValueError("No valid successful expert transitions")
            return np.concatenate((current[valid], following[valid]), axis=1)
        else:
            states = matrix(archive, "observations")
            final_rows = ogbench_final_rows(archive, len(states))
            boundaries = np.r_[0, np.flatnonzero(final_rows) + 1]

        successful = (
            flags(archive, "success", len(boundaries) - 1)
            if "success" in archive else np.ones(len(boundaries) - 1, dtype=np.bool_)
        )
        valid = np.repeat(successful, np.diff(boundaries))
        valid[boundaries[1:] - 1] = False
        if not valid.any():
            raise ValueError("No successful within-episode expert transitions")
        return np.concatenate((states[:-1][valid[:-1]], states[1:][valid[:-1]]), axis=1)
