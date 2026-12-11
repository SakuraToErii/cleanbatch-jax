# SPDX-License-Identifier: MIT

"""The task zoo: gymnasium's MuJoCo benchmark tasks, as batched numpy expressions.

Each class is a port of one ``gymnasium/envs/mujoco/*.py`` file, and keeps that file's
parameter names, defaults and, importantly, its quirks: whether the reward reads the
state before or after the step, which observations are clipped, how the reset noise is
drawn and in what order (so that a seeded reset reproduces gymnasium's exactly), and the
v4/v5 differences in how the survival bonus is computed. ``tests/test_equivalence.py``
checks every one of those against gymnasium itself.

Indexing note: ``qpos``, ``qvel`` and friends are ``(num_envs, ...)`` views, so
``qpos[ids, 1]`` is a batch of root heights, not one number.
"""

from __future__ import annotations

import numpy as np

from cleanbatch.task import Task


class HalfCheetahTask(Task):
    """gymnasium/envs/mujoco/half_cheetah_v4.py (v5 differs only in its `info` keys)."""

    name, xml, frame_skip, max_episode_steps = (
        "HalfCheetah",
        "half_cheetah.xml",
        5,
        1000,
    )
    shape = (9, 9, 6)

    def __init__(
        self,
        version=4,
        forward_reward_weight=1.0,
        ctrl_cost_weight=0.1,
        reset_noise_scale=0.1,
        exclude_current_positions_from_observation=True,
    ):
        self.version = version
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.reset_noise_scale = reset_noise_scale
        self.exclude = exclude_current_positions_from_observation

    def obs_size(self, model):
        return model.nq + model.nv - int(self.exclude)

    def reset(self, env, ids):
        n = ids.size
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(
            -self.reset_noise_scale, self.reset_noise_scale, (n, self.nq)
        )
        env.qvel[ids] = (
            self.qvel0
            + self.reset_noise_scale * env.np_random.standard_normal((n, self.nv))
        )

    def before_step(self, env, ids):
        env.cache["x_before"] = env.qpos[ids, 0].copy()

    def obs(self, env, ids=None):
        qpos = env.qpos if ids is None else env.qpos[ids]
        qvel = env.qvel if ids is None else env.qvel[ids]
        position = qpos[:, 1:] if self.exclude else qpos
        return np.concatenate((position, qvel), axis=1)

    def reward(self, env, actions, ids):
        x_velocity = (env.qpos[ids, 0] - env.cache["x_before"]) / env.dt
        ctrl_cost = self.ctrl_cost_weight * np.square(actions).sum(1)
        return self.forward_reward_weight * x_velocity - ctrl_cost

    def terminated(self, env, ids):
        return np.zeros(ids.size, np.bool_)


class HopperTask(Task):
    """gymnasium/envs/mujoco/hopper_v4.py and hopper_v5.py.

    The v4/v5 difference is the survival bonus on the step that ends an episode: v4 pays it
    (``float(is_healthy or terminate_when_unhealthy)``, always true by default) and v5 does
    not (``is_healthy * healthy_reward``).
    """

    name, xml, frame_skip, max_episode_steps = "Hopper", "hopper.xml", 4, 1000
    shape = (6, 6, 3)

    def __init__(
        self,
        version=4,
        forward_reward_weight=1.0,
        ctrl_cost_weight=1e-3,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        healthy_state_range=(-100.0, 100.0),
        healthy_z_range=(0.7, float("inf")),
        healthy_angle_range=(-0.2, 0.2),
        reset_noise_scale=5e-3,
        exclude_current_positions_from_observation=True,
    ):
        self.version = version
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.healthy_reward = healthy_reward
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.healthy_state_range = healthy_state_range
        self.healthy_z_range = healthy_z_range
        self.healthy_angle_range = healthy_angle_range
        self.reset_noise_scale = reset_noise_scale
        self.exclude = exclude_current_positions_from_observation

    def obs_size(self, model):
        return model.nq + model.nv - int(self.exclude)

    def reset(self, env, ids):
        n = ids.size
        s = self.reset_noise_scale
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-s, s, (n, self.nq))
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-s, s, (n, self.nv))

    def before_step(self, env, ids):
        env.cache["x_before"] = env.qpos[ids, 0].copy()

    def healthy(self, env, ids):
        """``is_healthy``: all of (qpos, qvel)[2:] within healthy_state_range, plus z and angle."""
        state = np.concatenate((env.qpos[ids], env.qvel[ids]), axis=1)[:, 2:]
        z, angle = env.qpos[ids, 1], env.qpos[ids, 2]
        lo, hi = self.healthy_state_range
        zlo, zhi = self.healthy_z_range
        alo, ahi = self.healthy_angle_range
        return (
            ((state > lo) & (state < hi)).all(1)
            & (z > zlo)
            & (z < zhi)
            & (angle > alo)
            & (angle < ahi)
        )

    def obs(self, env, ids=None):
        qpos = env.qpos if ids is None else env.qpos[ids]
        qvel = env.qvel if ids is None else env.qvel[ids]
        position = qpos[:, 1:] if self.exclude else qpos
        return np.concatenate((position, np.clip(qvel, -10, 10)), axis=1)

    def reward(self, env, actions, ids):
        x_velocity = (env.qpos[ids, 0] - env.cache["x_before"]) / env.dt
        healthy = self.healthy(env, ids)
        bonus = (
            self._survival_bonus(healthy, self.terminate_when_unhealthy, self.version)
            * self.healthy_reward
        )
        return (
            self.forward_reward_weight * x_velocity
            + bonus
            - self.ctrl_cost_weight * np.square(actions).sum(1)
        )

    def terminated(self, env, ids):
        return (~self.healthy(env, ids)) & self.terminate_when_unhealthy


class Walker2dTask(Task):
    """gymnasium/envs/mujoco/walker2d_v4.py and walker2d_v5.py (v5 also changes the xml)."""

    name, xml, frame_skip, max_episode_steps = "Walker2d", "walker2d.xml", 4, 1000
    shape = (9, 9, 6)

    def __init__(
        self,
        version=4,
        forward_reward_weight=1.0,
        ctrl_cost_weight=1e-3,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        healthy_z_range=(0.8, 2.0),
        healthy_angle_range=(-1.0, 1.0),
        reset_noise_scale=5e-3,
        exclude_current_positions_from_observation=True,
    ):
        self.version = version
        self.xml = "walker2d_v5.xml" if version >= 5 else "walker2d.xml"
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.healthy_reward = healthy_reward
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.healthy_z_range = healthy_z_range
        self.healthy_angle_range = healthy_angle_range
        self.reset_noise_scale = reset_noise_scale
        self.exclude = exclude_current_positions_from_observation

    def obs_size(self, model):
        return model.nq + model.nv - int(self.exclude)

    def reset(self, env, ids):
        n = ids.size
        s = self.reset_noise_scale
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-s, s, (n, self.nq))
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-s, s, (n, self.nv))

    def before_step(self, env, ids):
        env.cache["x_before"] = env.qpos[ids, 0].copy()

    def healthy(self, env, ids):
        z, angle = env.qpos[ids, 1], env.qpos[ids, 2]
        zlo, zhi = self.healthy_z_range
        alo, ahi = self.healthy_angle_range
        return (z > zlo) & (z < zhi) & (angle > alo) & (angle < ahi)

    def obs(self, env, ids=None):
        qpos = env.qpos if ids is None else env.qpos[ids]
        qvel = env.qvel if ids is None else env.qvel[ids]
        position = qpos[:, 1:] if self.exclude else qpos
        return np.concatenate((position, np.clip(qvel, -10, 10)), axis=1)

    def reward(self, env, actions, ids):
        x_velocity = (env.qpos[ids, 0] - env.cache["x_before"]) / env.dt
        healthy = self.healthy(env, ids)
        bonus = (
            self._survival_bonus(healthy, self.terminate_when_unhealthy, self.version)
            * self.healthy_reward
        )
        return (
            self.forward_reward_weight * x_velocity
            + bonus
            - self.ctrl_cost_weight * np.square(actions).sum(1)
        )

    def terminated(self, env, ids):
        return (~self.healthy(env, ids)) & self.terminate_when_unhealthy


class SwimmerTask(Task):
    """gymnasium/envs/mujoco/swimmer_v4.py (v5 differs only in its `info` keys)."""

    name, xml, frame_skip, max_episode_steps = "Swimmer", "swimmer.xml", 4, 1000
    shape = (5, 5, 2)

    def __init__(
        self,
        version=4,
        forward_reward_weight=1.0,
        ctrl_cost_weight=1e-4,
        reset_noise_scale=0.1,
        exclude_current_positions_from_observation=True,
    ):
        self.version = version
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.reset_noise_scale = reset_noise_scale
        self.exclude = exclude_current_positions_from_observation

    def obs_size(self, model):
        return model.nq + model.nv - 2 * int(self.exclude)

    def reset(self, env, ids):
        n, s = ids.size, self.reset_noise_scale
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-s, s, (n, self.nq))
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-s, s, (n, self.nv))

    def before_step(self, env, ids):
        env.cache["xy_before"] = env.qpos[ids, 0:2].copy()

    def obs(self, env, ids=None):
        qpos = env.qpos if ids is None else env.qpos[ids]
        qvel = env.qvel if ids is None else env.qvel[ids]
        position = qpos[:, 2:] if self.exclude else qpos
        return np.concatenate((position, qvel), axis=1)

    def reward(self, env, actions, ids):
        x_velocity = (env.qpos[ids, 0] - env.cache["xy_before"][:, 0]) / env.dt
        ctrl_cost = self.ctrl_cost_weight * np.square(actions).sum(1)
        return self.forward_reward_weight * x_velocity - ctrl_cost

    def terminated(self, env, ids):
        return np.zeros(ids.size, np.bool_)


class AntTask(Task):
    """gymnasium/envs/mujoco/ant_v4.py and ant_v5.py, optionally with contact forces.

    Both versions can put the clipped external contact forces in the observation and add a
    contact cost to the reward (``use_contact_forces`` in v4, off by default;
    ``include_cfrc_ext_in_observation`` in v5, on by default). Those need ``mjData.cfrc_ext``,
    which mj_step does not compute; cleanbatch asks mjbatch for ``post_constraint`` -- the same
    ``mj_rnePostConstraint`` call gymnasium makes after every step -- and the two then agree to
    the last bit. tests/test_equivalence.py covers the force-carrying variants too.
    """

    name, xml, frame_skip, max_episode_steps = "Ant", "ant.xml", 5, 1000
    shape = (15, 14, 8)

    def __init__(
        self,
        version=4,
        forward_reward_weight=1.0,
        ctrl_cost_weight=0.5,
        contact_forces=None,
        use_contact_forces=None,
        include_cfrc_ext_in_observation=None,
        contact_cost_weight=5e-4,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        healthy_z_range=(0.2, 1.0),
        contact_force_range=(-1.0, 1.0),
        reset_noise_scale=0.1,
        exclude_current_positions_from_observation=True,
        main_body="torso",
    ):
        if include_cfrc_ext_in_observation is not None:
            obs_contact_forces = bool(include_cfrc_ext_in_observation)
        elif use_contact_forces is not None:
            obs_contact_forces = bool(use_contact_forces)
        elif contact_forces is not None:
            obs_contact_forces = bool(contact_forces)
        else:
            obs_contact_forces = version >= 5  # gymnasium's own default in each version
        self.contact_forces = obs_contact_forces
        self.use_contact_cost = (
            contact_cost_weight != 0.0 if version >= 5 else obs_contact_forces
        )
        self.contact_cost_weight = contact_cost_weight
        self.contact_force_range = contact_force_range
        # xpos is the torso's world position, whose x drives the reward. cfrc_ext needs
        # post_constraint, which Task derives from this tuple.
        self.fields = (
            ("xpos", "cfrc_ext")
            if (self.contact_forces or self.use_contact_cost)
            else ("xpos",)
        )
        self.version = version
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.healthy_reward = healthy_reward
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.healthy_z_range = healthy_z_range
        self.reset_noise_scale = reset_noise_scale
        self.exclude = exclude_current_positions_from_observation
        self.main_body = main_body

    def bind_model(self, model):
        super().bind_model(model)
        self.torso = model.body(self.main_body).id

    def obs_size(self, model):
        size = model.nq + model.nv - 2 * int(self.exclude)
        if (
            self.contact_forces
        ):  # v4 stacks every body's force, v5 drops the world body's
            size += (model.nbody if self.version < 5 else model.nbody - 1) * 6
        return size

    def clipped_forces(self, env, ids):
        """gymnasium's contact_forces: cfrc_ext through contact_force_range. Shape (n, nbody, 6)."""
        return np.clip(env.f["cfrc_ext"][ids], *self.contact_force_range)

    def reset(self, env, ids):
        n = ids.size
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(
            -self.reset_noise_scale, self.reset_noise_scale, (n, self.nq)
        )
        env.qvel[ids] = (
            self.qvel0
            + self.reset_noise_scale * env.np_random.standard_normal((n, self.nv))
        )

    def before_step(self, env, ids):
        env.cache["xy_before"] = env.f["xpos"][ids, self.torso, :2].copy()

    def obs(self, env, ids=None):
        qpos = env.qpos if ids is None else env.qpos[ids]
        qvel = env.qvel if ids is None else env.qvel[ids]
        position = qpos[:, 2:] if self.exclude else qpos
        parts = [position, qvel]
        if self.contact_forces:
            cfrc = env.f["cfrc_ext"] if ids is None else env.f["cfrc_ext"][ids]
            forces = np.clip(cfrc, *self.contact_force_range)
            if self.version >= 5:
                forces = forces[:, 1:]
            parts.append(forces.reshape(forces.shape[0], -1))
        return np.concatenate(parts, axis=1)

    def healthy(self, env, ids):
        state = np.concatenate((env.qpos[ids], env.qvel[ids]), axis=1)
        zlo, zhi = self.healthy_z_range
        return np.isfinite(state).all(1) & (state[:, 2] >= zlo) & (state[:, 2] <= zhi)

    def reward(self, env, actions, ids):
        xy = env.f["xpos"][ids, self.torso, :2]
        x_velocity = (xy[:, 0] - env.cache["xy_before"][:, 0]) / env.dt
        healthy = self.healthy(env, ids)
        bonus = (
            self._survival_bonus(healthy, self.terminate_when_unhealthy, self.version)
            * self.healthy_reward
        )
        ctrl_cost = self.ctrl_cost_weight * np.square(actions).sum(1)
        contact_cost = 0.0
        if (
            self.use_contact_cost
        ):  # 5e-4 * sum of the clipped forces squared, as in gymnasium
            contact_cost = self.contact_cost_weight * np.square(
                self.clipped_forces(env, ids)
            ).sum((1, 2))
        return (
            self.forward_reward_weight * x_velocity + bonus - ctrl_cost - contact_cost
        )

    def terminated(self, env, ids):
        return (~self.healthy(env, ids)) & self.terminate_when_unhealthy


class InvertedPendulumTask(Task):
    """gymnasium/envs/mujoco/inverted_pendulum_v4.py and inverted_pendulum_v5.py.

    v4 pays 1.0 on every step including the one that terminates; v5 pays 0 there.
    """

    name, xml, frame_skip, max_episode_steps = (
        "InvertedPendulum",
        "inverted_pendulum.xml",
        2,
        1000,
    )
    shape = (2, 2, 1)

    def __init__(self, version=4, reset_noise_scale=0.01):
        self.version = version
        self.reset_noise_scale = reset_noise_scale

    def obs_size(self, model):
        return model.nq + model.nv

    def reset(self, env, ids):
        n, s = ids.size, self.reset_noise_scale
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-s, s, (n, self.nq))
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-s, s, (n, self.nv))

    def obs(self, env, ids=None):
        qpos = env.qpos if ids is None else env.qpos[ids]
        qvel = env.qvel if ids is None else env.qvel[ids]
        return np.concatenate((qpos, qvel), axis=1)

    def reward(self, env, actions, ids):
        if self.version < 5:
            return np.ones(ids.size)
        return (~self.terminated(env, ids)).astype(np.float64)

    def terminated(self, env, ids):
        ob = np.concatenate((env.qpos[ids], env.qvel[ids]), axis=1)
        return ~np.isfinite(ob).all(1) | (np.abs(ob[:, 1]) > 0.2)


class InvertedDoublePendulumTask(Task):
    """gymnasium/envs/mujoco/inverted_double_pendulum_v4.py and inverted_double_pendulum_v5.py.

    v5 keeps only the first constraint force in the observation (11 dims to 9) and drops the
    alive bonus on the terminating step.
    """

    name, xml, frame_skip, max_episode_steps = (
        "InvertedDoublePendulum",
        "inverted_double_pendulum.xml",
        5,
        1000,
    )
    shape = (3, 3, 1)
    fields = ("site_xpos", "qfrc_constraint")

    def __init__(self, version=4, healthy_reward=10.0, reset_noise_scale=0.1):
        self.version = version
        self.healthy_reward = healthy_reward
        self.reset_noise_scale = reset_noise_scale

    def obs_size(self, model):
        # [cart x] + [sin, cos of the two link angles] + [qvel] + [clip(qfrc_constraint)]
        return 1 + 2 * (model.nq - 1) + model.nv + (model.nv if self.version < 5 else 1)

    def reset(self, env, ids):
        n, s = ids.size, self.reset_noise_scale
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-s, s, (n, self.nq))
        env.qvel[ids] = self.qvel0 + s * env.np_random.standard_normal((n, self.nv))

    def obs(self, env, ids=None):
        qpos = env.qpos if ids is None else env.qpos[ids]
        qvel = env.qvel if ids is None else env.qvel[ids]
        qfrc_constraint = (
            env.f["qfrc_constraint"] if ids is None else env.f["qfrc_constraint"][ids]
        )
        constraint = np.clip(qfrc_constraint, -10, 10)
        if self.version >= 5:
            constraint = constraint[:, :1]  # v5 keeps only the first constraint force
        return np.concatenate(
            (
                qpos[:, :1],
                np.sin(qpos[:, 1:]),
                np.cos(qpos[:, 1:]),
                np.clip(qvel, -10, 10),
                constraint,
            ),
            axis=1,
        )

    def terminated(self, env, ids):
        return env.f["site_xpos"][ids, 0, 2] <= 1

    def reward(self, env, actions, ids):
        x, y = env.f["site_xpos"][ids, 0, 0], env.f["site_xpos"][ids, 0, 2]
        v1, v2 = env.qvel[ids, 1], env.qvel[ids, 2]
        dist_penalty = 0.01 * x**2 + (y - 2) ** 2
        vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
        alive = self.healthy_reward * (1.0 if self.version < 5 else ~(y <= 1))
        return alive - dist_penalty - vel_penalty
