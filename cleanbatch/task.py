# SPDX-License-Identifier: MIT

"""MuJoCo task interface for CleanBatch.

A task defines the model, frame skip and operations on batched mjbatch views.
In each operation, ``ids`` selects the simulations to update. Built-in tasks
use Gymnasium's reset distributions and draw from ``env.np_random`` so that
``BatchEnv.reset_sims`` can give each simulation its own random stream.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

# gymnasium ships the xml files the benchmarks are defined by. Cleanbatch points at them
# rather than vendoring copies, so a task means the same model gymnasium means.
_GYMNASIUM_ASSETS = (
    Path(__import__("gymnasium").__file__).parent / "envs" / "mujoco" / "assets"
)


def xml_path(name: str) -> str:
    """Absolute path to one of gymnasium's MuJoCo models, e.g. ``xml_path("half_cheetah.xml")``."""
    path = _GYMNASIUM_ASSETS / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist. cleanbatch takes the benchmark models from gymnasium's "
            f"installed package data; reinstall gymnasium if envs/mujoco/assets is missing."
        )
    return str(path)


class Task:
    """One MuJoCo task, as numpy expressions over an mjbatch Batch.

    Use ``fields`` for extra mjData arrays in ``env.f`` beyond qpos, qvel and ctrl.
    Use ``expand`` for per-simulation mjModel arrays in ``env.m`` needed at first reset.
    The optional ``seed(seed)`` hook runs at construction and on explicit seeded
    calls to ``env.reset``. It applies to the whole task instance.
    """

    name: str = ""
    xml: str = ""
    frame_skip: int = 1
    max_episode_steps: int | None = None
    fields: tuple[str, ...] = ()
    expand: tuple[str, ...] = ()
    # The dm_control stepping sequence ends with mj_step1 to refresh kinematics
    # for the new state. Built-in tasks follow Gymnasium's plain mj_step.
    legacy_step: bool = False
    # Expected model sizes, asserted when the task is built against its xml, so a port can
    # never silently drift from the model it was written for.
    shape: tuple[int, int, int] | None = None  # (nq, nv, nu)

    def build_model(self):
        """The MuJoCo model of this task. Override to tweak the model before it is copied into
        the batch (mjbatch copies it at construction, so a write after that reaches nobody).
        """
        return mujoco.MjModel.from_xml_path(xml_path(self.xml))

    @property
    def post_constraint(self) -> bool:
        """Whether the batch must end every step with ``mj_rnePostConstraint``.

        Derived from ``fields`` so it cannot fall out of sync: ``cfrc_ext`` and ``cacc`` are not
        part of MuJoCo's integration state, so ``mj_step`` never computes them, and gymnasium
        only has them because its ``do_simulation`` calls ``mj_rnePostConstraint`` after the
        step. Mjbatch does the same when this is true, which is what makes the contact-force
        tasks exact rather than approximately right.
        """
        return "cfrc_ext" in self.fields or "cacc" in self.fields

    def bind_model(self, model) -> None:
        """Called once by BatchEnv with the compiled model: record sizes, check assumptions."""
        if self.shape is not None:
            got = (model.nq, model.nv, model.nu)
            assert got == self.shape, (
                f"{self.name} was written for a model with (nq, nv, nu)={self.shape}, but {self.xml} "
                f"compiles to {got}. The task's obs/reward indexing assumes the original model."
            )
        self.nq, self.nv, self.nu = model.nq, model.nv, model.nu
        self.qpos0, self.qvel0 = model.qpos0.copy(), np.zeros(
            model.nv
        )  # a fresh MjData starts at rest
        self.obs_dim = self.obs_size(model)

    def obs_size(self, model) -> int:
        raise NotImplementedError

    # ---- the four expressions ---------------------------------------------------------
    def reset(self, env, ids: np.ndarray) -> None:
        """Write qpos/qvel (and anything else) for the simulations in ``ids``.

        Called right after ``Batch.reset(ids)``, so the state starts from the model's
        ``qpos0``/``qvel0``; cleanbatch runs ``mj_forward`` afterwards, so derived fields are
        valid before anything reads them. This mirrors gymnasium's ``reset()`` = mj_resetData
        then ``set_state`` (which itself ends in mj_forward).
        """
        raise NotImplementedError

    def before_step(self, env, ids: np.ndarray) -> None:
        """Snapshot whatever reward() will need from before the step. Default: nothing."""

    def obs(self, env, ids: np.ndarray | None = None) -> np.ndarray:
        """The (num_envs, obs_dim) observation of every simulation."""
        raise NotImplementedError

    def reward(self, env, actions: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """The (len(ids),) reward of the simulations that just stepped."""
        raise NotImplementedError

    def terminated(self, env, ids: np.ndarray) -> np.ndarray:
        """The (len(ids),) termination flags after the step."""
        raise NotImplementedError

    def info(self, env, actions: np.ndarray, ids: np.ndarray) -> dict[str, np.ndarray]:
        """Optional per-simulation diagnostics, each of length len(ids)."""
        return {}

    # ---- helpers shared by the ports ---------------------------------------------------
    @staticmethod
    def _survival_bonus(
        healthy: np.ndarray, terminate_when_unhealthy: bool, version: int
    ) -> np.ndarray:
        """gymnasium's healthy_reward: v4 pays it whenever it is about to end the episode too
        (``float(is_healthy or terminate_when_unhealthy)``), v5 only while healthy."""
        return (
            healthy if version >= 5 else (healthy | terminate_when_unhealthy)
        ).astype(np.float64)
