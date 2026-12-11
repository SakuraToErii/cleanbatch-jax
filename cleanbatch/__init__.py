# SPDX-License-Identifier: MIT

"""cleanbatch: gymnasium-compatible MuJoCo environments that run as one batch on CPU.

cleanrl's algorithms are one readable file each, and they all speak the same env
interface: ``obs, reward, term, trunc, info = envs.step(action)``. Cleanbatch provides
that interface on top of mjbatch, so the same algorithm file trains on 4096 simulations
stepped in parallel across CPU cores instead of one simulation per Python step::

    import cleanbatch as cb
    envs = cb.make("HalfCheetah-v4", num_envs=4096)
    # or cb.make("dm_control/cheetah-run-v0", num_envs=4096)
    obs, _ = envs.reset(seed=0)
    obs, reward, terminated, truncated, info = envs.step(actions)

The environments are gymnasium ``VectorEnv``s, so ``gym.wrappers.vector.*`` (record
episode statistics, normalize observations and rewards, clip actions) wrap them unchanged,
and cleanrl's own wrapper stack has a vector equivalent for each piece.

Difference from cleanrl's own files, in one line each:

* the env comes from ``cb.make(...)``, not ``gym.vector.SyncVectorEnv([make_env(i) ...])``
* there is no per-env ``make_env``, and episode statistics come from the vector wrapper
* ``infos["episode"]`` carries the returns of the episodes that just ended (an array),
  not ``infos["final_info"]`` (a list)

See README.md for the tasks that are exact replicas of gymnasium's models, the tasks that
are deliberately not supported, and how the equivalence is tested.
"""

from __future__ import annotations

import inspect
import pathlib
import warnings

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
    "BatchEnv",
    "Task",
    "make",
    "register",
    "TASKS",
    "GYM_TASKS",
    "UNSUPPORTED",
    "xml_path",
    "__version__",
]

__version__ = "0.1.0"

#: name -> (task class, the arguments it is built with). The name is what `make` resolves and
#: what the gymnasium equivalence tests compare against `gym.make`.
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


def vendored_mjbatch_root() -> pathlib.Path:
    """The vendored mjbatch source tree, if this is a checkout of the repository."""
    here = pathlib.Path(__file__).resolve()
    candidate = here.parents[1] / "vendor" / "mjbatch" / "src" / "mjbatch"
    return candidate if candidate.is_dir() else pathlib.Path()


def _warn_if_extension_is_stale() -> None:
    """Shout if the compiled mjbatch extension is older than the C++ it was built from.

    Not paranoia: uv decides whether a path dependency is up to date from its *metadata*, not
    from its sources, so after editing ``vendor/mjbatch/src/mjbatch/csrc/*`` a plain
    ``uv sync`` reports "Checked 44 packages" and leaves the old extension installed -- which
    then silently runs the previous physics. Comparing timestamps makes that impossible to
    miss.
    """
    try:
        import mjbatch._bindings as bindings
    except ImportError:  # a checkout that has not been built yet; uv sync will say so
        return
    root = vendored_mjbatch_root()
    extension = pathlib.Path(getattr(bindings, "__file__", "") or "")
    sources = [p for p in (root / "csrc").glob("*") if p.is_file()] if root else []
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
      num_envs: how many simulations share the batch (what cleanrl calls ``--num-envs``).
      num_threads: mjbatch's thread pool; 0 uses every logical CPU.
      seed: seeds the reset distribution (one generator per batch, see the README).
      **kwargs: the task's own gymnasium parameter names (e.g. ``ctrl_cost_weight=0.2``), or
        ``max_episode_steps=``, ``dtype=`` and ``legacy_step=``. An unknown name raises,
        listing what the task does take, so a typo cannot silently train something else.
        ``legacy_step`` defaults to the task's own -- off for the gymnasium ports, whose
        reference steps with plain ``mj_step``, and on for the DMC ones, where dm_control's
        default sequence (``mj_step2``/``mj_step``/a trailing ``mj_step1``, so the fields a
        task reads are in sync with the new state) is what the suite's numbers were made with.
    """
    if name not in TASKS:
        raise ValueError(
            f"Unknown task {name!r}. Known: {sorted(TASKS)}. Deliberately unsupported: {UNSUPPORTED}"
        )
    task_class, fixed = TASKS[name]
    # The name itself decides `fixed` (dm_control/walker-walk-v0 *is* move_speed=1), so passing
    # one is a request for a different task, and the registered name for it is the answer.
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


# the check runs last: the function above has to exist before it is called
_warn_if_extension_is_stale()
