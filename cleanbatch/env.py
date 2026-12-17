# SPDX-License-Identifier: MIT

"""BatchEnv: a gymnasium VectorEnv whose sub-environments live in one mjbatch Batch.

The contract is gymnasium's vector environment contract, and the autoreset mode is
NEXT_STEP, which is gymnasium's default. Concretely, in each ``step``:

* simulations that ended on the *previous* step are reset, and the action you passed for
  them is dropped, returning their reset observation with reward 0 and done False. This
  is what gymnasium's own ``SyncVectorEnv`` does (see its ``step``), so anything written
  against a gymnasium vector env behaves here too.
* every other simulation takes its action, steps ``frame_skip`` MuJoCo substeps in C on
  the thread pool, and reports its observation, reward and flags.
* the step that ends an episode returns the final observation. PPO uses it to
  bootstrap time limits when the episode was truncated and did not terminate.

Training uses ``step_subset`` and ``reset_sims`` to control resets explicitly.
"""

from __future__ import annotations

import numpy as np
from gymnasium.error import ClosedEnvironmentError
from gymnasium.spaces import Box
from gymnasium.utils import seeding
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
from mjbatch import Batch

from cleanbatch.task import Task


class BatchEnv(VectorEnv):
    metadata = VectorEnv.metadata | {"autoreset_mode": AutoresetMode.NEXT_STEP}

    def __init__(
        self,
        task: Task,
        num_envs: int = 1,
        num_threads: int = 0,
        seed: int | None = None,
        max_episode_steps: int | None = None,
        dtype: type = np.float64,
        legacy_step: bool | None = None,
    ):
        """``num_threads=0`` uses every logical CPU. ``max_episode_steps``: None means the task's
        own horizon, a positive number overrides it, and 0 never truncates. ``dtype`` is what the
        bound views use (float64 matches gymnasium bit for bit, float32 halves the memory traffic).
        ``legacy_step`` overrides the task's stepping style (see :class:`cleanbatch.Task`).
        """
        self.task = task
        self.model = task.build_model()
        task.bind_model(self.model)
        self.frame_skip = task.frame_skip
        self.dtype = dtype
        self.legacy_step = (
            task.legacy_step if legacy_step is None else bool(legacy_step)
        )
        self.max_episode_steps = (
            task.max_episode_steps
            if max_episode_steps is None
            else (max_episode_steps or None)
        )
        self.num_envs = int(num_envs)
        self.nu = self.model.nu
        self.cache: dict[str, np.ndarray] = {}  # scratch for before_step -> reward
        # post_constraint ends every step with mj_rnePostConstraint, the only way cfrc_ext and
        # cacc come to exist, and exactly what gymnasium's do_simulation does -- so a task that
        # reads them agrees with gymnasium instead of reading zeros. legacy_step switches the
        # step itself from mj_step to dm_control's mj_step2/mj_step1 split.
        self._batch = Batch(
            self.model,
            self.num_envs,
            num_threads,
            False,
            task.post_constraint,
            self.legacy_step,
        )
        self._num_threads = self._batch.num_threads

        # Bind every field up front: mjbatch only copies out the fields bound before a call.
        names = ("qpos", "qvel", "ctrl", *task.fields)
        self.f = {name: self._batch.bind(name, dtype) for name in names}
        self.m = {name: self._batch.expand(name, dtype) for name in task.expand}

        # State the vector contract needs. single_* are what a single simulation looks like;
        # the batch spaces stack them, exactly as gymnasium's own vector envs do.
        # Observation dtype follows the bound views; action bounds stay float32, matching
        # gymnasium's MuJoCo envs.
        self.single_observation_space = Box(
            -np.inf, np.inf, (task.obs_dim,), dtype=dtype
        )
        ctrl_range = self.model.actuator_ctrlrange.astype(np.float32)
        self.single_action_space = Box(
            ctrl_range[:, 0], ctrl_range[:, 1], dtype=np.float32
        )
        self.observation_space = Box(
            np.full((self.num_envs, task.obs_dim), -np.inf, dtype=dtype),
            np.full((self.num_envs, task.obs_dim), np.inf, dtype=dtype),
            dtype=dtype,
        )
        self.action_space = batch_space(self.single_action_space, self.num_envs)

        self._elapsed = np.zeros(self.num_envs, np.int64)
        self._autoreset = np.zeros(self.num_envs, np.bool_)
        self._np_random, self._np_random_seed = seeding.np_random(seed)
        if hasattr(self.task, "seed"):
            self.task.seed(seed)
        self._reset_ids(np.arange(self.num_envs))

    # ---- convenience views -------------------------------------------------------------
    @property
    def qpos(self) -> np.ndarray:
        return self.f["qpos"]

    @property
    def qvel(self) -> np.ndarray:
        return self.f["qvel"]

    @property
    def ctrl(self) -> np.ndarray:
        return self.f["ctrl"]

    @property
    def dt(self) -> float:
        return self.model.opt.timestep * self.frame_skip

    @property
    def num_threads(self) -> int:
        return self._num_threads

    # ---- the vector contract -----------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._np_random, self._np_random_seed = seeding.np_random(seed)
            if hasattr(self.task, "seed"):
                self.task.seed(seed)
        mask = None
        if options is not None and "reset_mask" in options:
            mask = np.asarray(options["reset_mask"], np.bool_)
            assert mask.shape == (
                self.num_envs,
            ), f"reset_mask must have shape ({self.num_envs},)"
        self._reset_ids(
            np.flatnonzero(mask) if mask is not None else np.arange(self.num_envs)
        )
        return self.task.obs(self), {}

    def step(self, actions):
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs, self.nu):
            raise ValueError(
                f"Expected actions of shape {(self.num_envs, self.nu)}, got {actions.shape}"
            )
        actions = actions.astype(self.dtype, copy=False)

        # NEXT_STEP autoreset: the simulations that finished last step restart here, and this
        # step's action for them is discarded, exactly as gymnasium's SyncVectorEnv does.
        # Note the second flatnonzero re-reads the flags: _reset_ids clears them in place, so a
        # view taken before the call would alias and the reset simulations would step too.
        resets = np.flatnonzero(self._autoreset)
        ids = np.flatnonzero(
            ~self._autoreset
        )  # before _reset_ids clears those flags in place
        if resets.size:
            self._reset_ids(resets)

        terminated = np.zeros(self.num_envs, np.bool_)
        truncated = np.zeros(self.num_envs, np.bool_)
        reward = np.zeros(self.num_envs, self.dtype)
        infos: dict[str, np.ndarray] = {}

        if ids.size:
            self.task.before_step(self, ids)
            self.ctrl[ids] = actions[ids]
            self._batch.step(
                ids, nstep=self.frame_skip
            )  # all of them, in C, GIL released
            self._elapsed[ids] += 1
            reward[ids] = self.task.reward(self, actions[ids], ids)
            terminated[ids] = self.task.terminated(self, ids)
            if self.max_episode_steps is not None:
                truncated[ids] = self._elapsed[ids] >= self.max_episode_steps
            for key, values in self.task.info(self, actions[ids], ids).items():
                infos[key] = np.zeros(
                    (self.num_envs, *np.shape(values)[1:]), np.asarray(values).dtype
                )
                infos[key][ids] = values

        self._autoreset = terminated | truncated
        return self.task.obs(self), reward, terminated, truncated, infos

    def expand_field(self, name: str, dtype: type | None = None) -> np.ndarray:
        """Return the live (num_envs, ...) view of an mjModel field in ``env.m``.

        Fields declared in ``Task.expand`` are available at the first reset. Other
        fields are allocated on first access. Writes persist across resets.
        Call ``set_const()`` after changes that affect derived model constants.
        """
        if name not in self.m:
            self.m[name] = self._batch.expand(name, dtype)
        return self.m[name]

    def set_const(self, ids: np.ndarray | None = None) -> None:
        """Recompute MuJoCo model constants after editing expanded fields.

        Omit ``ids`` for all simulations, or pass sorted unique int32/int64 indices
        or a boolean mask of length ``num_envs``. When a derived field first needs
        per-simulation storage, mjbatch recomputes it across the whole batch.
        Simulation state is preserved.
        """
        if self._batch is None:
            raise ClosedEnvironmentError("Cannot recompute constants on a closed environment")
        self._batch.set_const(None if ids is None else np.ascontiguousarray(ids))

    def reset_sims(
        self,
        ids: np.ndarray,
        rngs: list[np.random.Generator],
    ) -> np.ndarray:
        """Reset selected simulations in one batch call using an independent RNG per simulation."""
        sim_ids = np.ascontiguousarray(ids, dtype=np.intp)
        if sim_ids.size == 0:
            return np.empty((0, self.task.obs_dim), dtype=self.dtype)
        if sim_ids.size != len(rngs):
            raise ValueError(f"Expected {sim_ids.size} RNGs for reset_sims, got {len(rngs)}")
        self._batch.reset(sim_ids)
        saved_random = self._np_random
        try:
            for sim_id, sim_rng in zip(sim_ids, rngs, strict=True):
                self._np_random = sim_rng
                self.task.reset(self, np.array([int(sim_id)], dtype=np.intp))
        finally:
            self._np_random = saved_random
        self._batch.forward(sim_ids)
        self._elapsed[sim_ids] = 0
        self._autoreset[sim_ids] = False
        return self.task.obs(self, sim_ids)

    def step_subset(
        self,
        ids: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Step only ``ids`` (sorted unique indices) with ``actions`` without autoreset."""
        sim_ids = np.ascontiguousarray(ids, dtype=np.intp)
        action_array = np.asarray(actions)
        if action_array.shape != (sim_ids.size, self.nu):
            raise ValueError(
                f"Expected actions of shape {(sim_ids.size, self.nu)}, got {action_array.shape}"
            )
        if sim_ids.size == 0:
            return (
                np.empty((0, self.task.obs_dim), dtype=self.dtype),
                np.empty((0,), dtype=self.dtype),
                np.empty((0,), dtype=np.bool_),
                np.empty((0,), dtype=np.bool_),
                {},
            )
        # Match Gymnasium control costs in the incoming action precision.
        self.task.before_step(self, sim_ids)
        self.ctrl[sim_ids] = action_array
        self._batch.step(sim_ids, nstep=self.frame_skip)
        self._elapsed[sim_ids] += 1
        reward = self.task.reward(self, action_array, sim_ids).astype(self.dtype, copy=False)
        terminated = np.asarray(self.task.terminated(self, sim_ids), dtype=np.bool_)
        if self.max_episode_steps is not None:
            truncated = self._elapsed[sim_ids] >= self.max_episode_steps
        else:
            truncated = np.zeros(sim_ids.size, dtype=np.bool_)
        infos = {
            key: np.asarray(values)
            for key, values in self.task.info(self, action_array, sim_ids).items()
        }
        return self.task.obs(self, sim_ids), reward, terminated, truncated, infos

    def close(self, **kwargs):
        self.f.clear()
        self.m.clear()
        self.cache.clear()
        self._batch = None
        self.closed = True

    def __repr__(self) -> str:
        # legacy_step is only shown when it is on: it is the surprising case (dm_control's
        # pipeline rather than gymnasium's), and the gymnasium ports would carry noise.
        legacy = ", legacy_step=True" if self.legacy_step else ""
        return (
            f"BatchEnv({self.task.name}, num_envs={self.num_envs}, "
            f"num_threads={self.num_threads}{legacy})"
        )

    # ---- internals ---------------------------------------------------------------------
    def _reset_ids(self, ids: np.ndarray) -> None:
        if ids.size == 0:
            return
        self._batch.reset(ids)  # mj_resetData (then mj_forward), back to qpos0/qvel0
        self.task.reset(
            self, ids
        )  # so the task writes qpos/qvel after it, as set_state does
        self._batch.forward(
            ids
        )  # mj_forward, so derived fields are valid before obs reads them
        self._elapsed[ids] = 0
        self._autoreset[ids] = False
