# SPDX-License-Identifier: MIT

"""Gymnasium-compatible MuJoCo environments batched on the CPU with mjbatch.

Use ``make`` with a name in ``TASKS``, or add a custom task with ``register``::

    from contextlib import closing
    import cleanbatch as cb

    with closing(cb.make("HalfCheetah-v4", num_envs=16)) as envs:
        obs, _ = envs.reset(seed=0)
        obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
"""

from __future__ import annotations

import inspect
import pathlib
import warnings

import mjbatch._bindings

from cleanbatch.env import BatchEnv
from cleanbatch.task import Task, xml_path
from cleanbatch.tasks import (
    AntTask,
    HalfCheetahTask,
    HopperTask,
    InvertedDoublePendulumTask,
    InvertedPendulumTask,
    SwimmerTask,
    Walker2dTask,
)
from cleanbatch.tasks_arms import PusherTask, ReacherTask
from cleanbatch.tasks_humanoid import HumanoidStandupTask, HumanoidTask

__all__ = [
    "GYM_TASKS",
    "TASKS",
    "UNSUPPORTED",
    "BatchEnv",
    "Task",
    "__version__",
    "make",
    "register",
    "xml_path",
]

__version__ = "0.1.0"

#: Built-in task names and the constructor arguments fixed by each name.
GYM_TASKS: dict[str, tuple[type, dict]] = {
    "HalfCheetah-v4": (HalfCheetahTask, {"version": 4}),
    "HalfCheetah-v5": (HalfCheetahTask, {"version": 5}),
    "Hopper-v4": (HopperTask, {"version": 4}),
    "Hopper-v5": (HopperTask, {"version": 5}),
    "Walker2d-v4": (Walker2dTask, {"version": 4}),
    "Walker2d-v5": (Walker2dTask, {"version": 5}),
    "Swimmer-v4": (SwimmerTask, {"version": 4}),
    "Swimmer-v5": (SwimmerTask, {"version": 5}),
    "Ant-v4": (AntTask, {"version": 4}),
    "Ant-v5": (AntTask, {"version": 5}),
    "InvertedPendulum-v4": (InvertedPendulumTask, {"version": 4}),
    "InvertedPendulum-v5": (InvertedPendulumTask, {"version": 5}),
    "InvertedDoublePendulum-v4": (InvertedDoublePendulumTask, {"version": 4}),
    "InvertedDoublePendulum-v5": (InvertedDoublePendulumTask, {"version": 5}),
    "Reacher-v4": (ReacherTask, {"version": 4}),
    "Reacher-v5": (ReacherTask, {"version": 5}),
    "Pusher-v5": (PusherTask, {"version": 5}),
    "Humanoid-v4": (HumanoidTask, {"version": 4}),
    "Humanoid-v5": (HumanoidTask, {"version": 5}),
    "HumanoidStandup-v4": (HumanoidStandupTask, {"version": 4}),
    "HumanoidStandup-v5": (HumanoidStandupTask, {"version": 5}),
}

TASKS: dict[str, tuple[type, dict]] = dict(GYM_TASKS)

#: Tasks gymnasium registers that cleanbatch deliberately does not implement.
UNSUPPORTED = {
    "Pusher-v4": "gymnasium itself raises for it on mujoco>=3, so there is nothing to be equal to",
}


def vendored_mjbatch_root() -> pathlib.Path | None:
    """The vendored mjbatch source tree, if this is a checkout of the repository."""
    here = pathlib.Path(__file__).resolve()
    candidate = here.parents[1] / "vendor" / "mjbatch" / "src" / "mjbatch"
    return candidate if candidate.is_dir() else None


def _warn_if_extension_is_stale() -> None:
    """Warn when uv has reused a build older than the local C++ sources."""
    root = vendored_mjbatch_root()
    if root is None:
        return
    extension = pathlib.Path(mjbatch._bindings.__file__)
    sources = [p for p in (root / "csrc").glob("*") if p.is_file()]
    if not sources or not extension.is_file():
        return
    newest = max(sources, key=lambda p: p.stat().st_mtime)
    if extension.stat().st_mtime < newest.stat().st_mtime:
        warnings.warn(
            f"the mjbatch extension ({extension.name}) is older than {newest.name} in the "
            f"vendored source, so it is running stale C++. Rebuild with: "
            f"uv sync --reinstall-package mjbatch",
            RuntimeWarning,
            stacklevel=2,
        )


def register(name: str, task_class, **fixed) -> None:
    """Add a task: ``register("MyTask-v0", MyTask, version=0)``."""
    TASKS[name] = (task_class, fixed)


#: BatchEnv's own arguments, which `make` keeps for itself.
_ENV_ARGUMENTS = {"max_episode_steps", "dtype", "legacy_step"}


def make(
    name: str,
    num_envs: int = 1,
    num_threads: int = 0,
    seed: int | None = None,
    **kwargs,
) -> BatchEnv:
    """Build a batched environment.

    Args:
      name: a key of :data:`TASKS`, e.g. ``"HalfCheetah-v4"``.
      num_envs: how many simulations share the batch.
      num_threads: mjbatch's thread pool; 0 uses every logical CPU.
      seed: seeds the batch's reset generator and the task's optional seed hook.
      **kwargs: the task's own gymnasium parameter names (e.g. ``ctrl_cost_weight=0.2``), or
        ``max_episode_steps=``, ``dtype=`` and ``legacy_step=``. An unknown name raises,
        listing what the task does take, so a typo cannot silently train something else.
        ``legacy_step`` overrides the task's stepping mode. Built-in tasks use
        Gymnasium's plain ``mj_step`` by default.
    """
    if name not in TASKS:
        raise ValueError(
            f"Unknown task {name!r}. Known: {sorted(TASKS)}. Deliberately unsupported: {UNSUPPORTED}"
        )
    task_class, fixed = TASKS[name]
    pinned = sorted(set(kwargs) & set(fixed))
    if pinned:
        raise TypeError(
            f"{name} fixes {pinned} in its name ({fixed}). Use the registered name that means "
            f"what you want, or `register` your own."
        )
    takes = (
        set(inspect.signature(task_class.__init__).parameters) - {"self"} - set(fixed)
    )
    task_kwargs = {key: kwargs.pop(key) for key in list(kwargs) if key in takes}
    unknown = set(kwargs) - _ENV_ARGUMENTS
    if unknown:
        raise TypeError(
            f"{name} got unexpected arguments {sorted(unknown)}. It takes {sorted(takes)} "
            f"or {sorted(_ENV_ARGUMENTS)}."
        )
    return BatchEnv(
        task_class(**fixed, **task_kwargs),
        num_envs=num_envs,
        num_threads=num_threads,
        seed=seed,
        **kwargs,
    )


_warn_if_extension_is_stale()
