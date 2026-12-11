# SPDX-License-Identifier: MIT

"""The task interface: what an environment must provide to be run as a batch.

A Task is the readable, auditable half of cleanbatch. It holds the MuJoCo xml, the
frame skip, and four numpy expressions over the live ``(num_envs, ...)`` views that
mjbatch binds. The per-step path has no per-simulation Python: ``obs``, ``reward`` and
``terminated`` are whole-batch expressions, and ``ids`` says which simulations just
stepped (the others were idle this step because they were being reset). ``reset`` is
where per-simulation Python is allowed, because it draws from the task's random
generator in a fixed order: the Gymnasium reset distributions are vectorised, while the
DMC ports loop over ``ids`` so that ``num_envs=1`` consumes dm_control's ``RandomState``
in dm_control's order.

The ports come in two families, each pinned to its own reference:

* ``tasks.py``, ``tasks_arms.py`` and ``tasks_humanoid.py`` are line-by-line ports of the
  matching ``gymnasium.envs.mujoco`` environments, and ``tests/test_equivalence.py``
  drives both side by side from the same state with the same actions and asserts the
  observations, rewards and terminations are equal to 1e-12.
* ``tasks_dmc.py`` ports ``dm_control.suite``, and ``tests/test_dmc_equivalence.py`` does
  the same against ``suite.load`` in both of dm_control's stepping styles, plus a
  batched check that every row of a 16-simulation batch reads what dm_control reads.

If you change a task, the test for its family is the specification.

To write your own, subclass Task: see the pendulum example in the README.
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

    Attributes the subclass sets: ``name``, ``xml``, ``frame_skip``, ``max_episode_steps``,
    ``fields`` (extra mjData fields to bind, beyond qpos/qvel/ctrl) and, for tasks whose
    observations or rewards read them, ``derived`` (list of derived fields). Actions are
    written straight to ``ctrl``, which MuJoCo clamps to the actuator range exactly as
    gymnasium's ``do_simulation`` does.
    """

    name: str = ""
    xml: str = ""
    frame_skip: int = 1
    max_episode_steps: int | None = None
    fields: tuple[str, ...] = ()
    # MjModel fields expanded per simulation (mjbatch expand). Empty for gymnasium ports;
    # DMC Reacher writes the target's geom_pos this way, because that target lives on the
    # model, not in qpos.
    expand: tuple[str, ...] = ()
    # Step the way dm_control does by default instead of gymnasium's plain mj_step.
    # dm_control's own name for it is legacy_step: `mj_step2` for the substep the previous
    # call's sync started, `mj_step` for the rest, and a trailing `mj_step1` that leaves the
    # position and velocity dependent fields (kinematics, qfrc_bias/passive, efc, the position
    # and velocity sensors) in sync with the *new* state -- where plain mj_step leaves them one
    # substep behind, since MuJoCo associates a sensor reading with a state transition. The
    # control is not delayed by it: MuJoCo computes the actuation in mj_step2. MuJoCo's
    # authors call plain mj_step the cleaner of the two (mixed time references is their
    # complaint, see google-deepmind/mujoco#498) while the suite's published numbers are the
    # legacy ones, so the DMC ports turn it on and it can be turned off per environment. The
    # gymnasium ports are only gymnasium-exact with it off.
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
