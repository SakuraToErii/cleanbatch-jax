# SPDX-License-Identifier: MIT

"""The two Humanoid tasks, whose observations read every derived field their model has.

Their observations are the reason cleanbatch asks mjbatch for ``post_constraint``: they
contain ``cinert`` (com inertia), ``cvel`` (com velocity), ``qfrc_actuator`` and ``cfrc_ext``
(contact forces), and the last of those is the one ``mj_step`` never computes. With the
``mj_rnePostConstraint`` call that gymnasium's ``do_simulation`` makes after every step, all
four agree with gymnasium to the last bit; without it, the contact-force block would be a
block of zeros and every observation would be silently wrong.

v4 and v5 differ in how much of each field they keep (v4 stacks whole arrays, v5 drops the
world body's row and the root's first six forces), and in the contact cost v5 adds to the
reward. HumanoidStandup shares the observation layout but has its own reward: it pays for
standing up as fast as possible, at ``/ timestep`` rather than ``/ dt``.
"""

from __future__ import annotations

import numpy as np

from cleanbatch.task import Task


def mass_center(env, ids):
    """gymnasium's mass_center: body-mass-weighted mean of the body com positions, x and y."""
    if "body_mass" in env.m:
        mass = env.m["body_mass"][ids, :, None]  # (n, nbody, 1)
        return (env.f["xipos"][ids] * mass).sum(axis=1) / mass.sum(axis=1)
    mass = env.model.body_mass[:, None]  # (nbody, 1)
    return (env.f["xipos"][ids] * mass).sum(axis=1) / mass.sum()


class HumanoidTask(Task):
    """gymnasium/envs/mujoco/humanoid_v4.py and humanoid_v5.py."""

    name, xml, frame_skip, max_episode_steps = "Humanoid", "humanoid.xml", 5, 1000
    shape = (24, 23, 17)
    fields = ("xipos", "cinert", "cvel", "qfrc_actuator", "cfrc_ext")

    def __init__(
        self,
        version=4,
        forward_reward_weight=1.25,
        ctrl_cost_weight=0.1,
        contact_cost_weight=5e-7,
        contact_cost_range=(-np.inf, 10.0),
        healthy_reward=5.0,
        terminate_when_unhealthy=True,
        healthy_z_range=(1.0, 2.0),
        reset_noise_scale=1e-2,
        exclude_current_positions_from_observation=True,
        include_cinert_in_observation=True,
        include_cvel_in_observation=True,
        include_qfrc_actuator_in_observation=True,
        include_cfrc_ext_in_observation=True,
    ):
        self.version = version
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.contact_cost_weight = contact_cost_weight
        self.contact_cost_range = contact_cost_range
        self.healthy_reward = healthy_reward
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.healthy_z_range = healthy_z_range
        self.reset_noise_scale = reset_noise_scale
        self.exclude = exclude_current_positions_from_observation
        # v4 has no switches: it always stacks the whole arrays. v5 has one per block.
        self.include = (
            include_cinert_in_observation,
            include_cvel_in_observation,
            include_qfrc_actuator_in_observation,
            include_cfrc_ext_in_observation,
        )

    def obs_size(self, model):
        size = model.nq - 2 * int(self.exclude) + model.nv
        if self.version < 5:
            return (
                size + model.nbody * 10 + model.nbody * 6 + model.nv + model.nbody * 6
            )
        cinert, cvel, qfrc, cfrc = self.include
        size += (model.nbody - 1) * 10 * cinert
        size += (model.nbody - 1) * 6 * cvel
        size += (model.nv - 6) * qfrc
        size += (model.nbody - 1) * 6 * cfrc
        return size

    def _blocks(self, env, ids):
        """The four derived blocks, sliced the way this version wants them."""
        if self.version < 5:
            return (
                env.f["cinert"][ids].reshape(ids.size, -1),
                env.f["cvel"][ids].reshape(ids.size, -1),
                env.f["qfrc_actuator"][ids],
                env.f["cfrc_ext"][ids].reshape(ids.size, -1),
            )
        cinert, cvel, qfrc, cfrc = self.include
        empty = np.zeros((ids.size, 0), dtype=env.dtype)
        return (
            (
                env.f["cinert"][ids][:, 1:].reshape(ids.size, -1)
                if cinert
                else empty
            ),
            (
                env.f["cvel"][ids][:, 1:].reshape(ids.size, -1)
                if cvel
                else empty
            ),
            env.f["qfrc_actuator"][ids][:, 6:] if qfrc else empty,
            (
                env.f["cfrc_ext"][ids][:, 1:].reshape(ids.size, -1)
                if cfrc
                else empty
            ),
        )

    def reset(self, env, ids):
        n, s = ids.size, self.reset_noise_scale
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-s, s, (n, self.nq))
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-s, s, (n, self.nv))

    def before_step(self, env, ids):
        env.cache["com_before"] = mass_center(env, ids)[:, :2].copy()

    def obs(self, env, ids=None):
        if ids is None:
            ids = np.arange(env.num_envs)
            qpos, qvel = env.qpos, env.qvel
        else:
            qpos, qvel = env.qpos[ids], env.qvel[ids]
        position = qpos[:, 2:] if self.exclude else qpos
        return np.concatenate((position, qvel, *self._blocks(env, ids)), axis=1)

    def healthy(self, env, ids):
        zlo, zhi = self.healthy_z_range
        z = env.qpos[ids, 2]
        return (z > zlo) & (z < zhi)

    def contact_cost(self, env, ids):
        """v5's contact cost: sum of squared forces, through _contact_cost_range."""
        total = self.contact_cost_weight * np.square(env.f["cfrc_ext"][ids]).sum((1, 2))
        return np.clip(total, *self.contact_cost_range)

    def reward(self, env, actions, ids):
        com = mass_center(env, ids)[:, :2]
        x_velocity = (com[:, 0] - env.cache["com_before"][:, 0]) / env.dt
        healthy = self.healthy(env, ids)
        bonus = (
            self._survival_bonus(healthy, self.terminate_when_unhealthy, self.version)
            * self.healthy_reward
        )
        ctrl_cost = self.ctrl_cost_weight * np.square(env.ctrl[ids]).sum(1)
        reward = self.forward_reward_weight * x_velocity + bonus - ctrl_cost
        if self.version >= 5:  # v5 pays for the contact forces too
            reward = reward - self.contact_cost(env, ids)
        return reward

    def terminated(self, env, ids):
        return (~self.healthy(env, ids)) & self.terminate_when_unhealthy


class HumanoidStandupTask(Task):
    """gymnasium/envs/mujoco/humanoidstandup_v4.py and humanoidstandup_v5.py.

    Same body and observation layout as Humanoid; the reward is "how high is the torso, and how
    fast", divided by the *model timestep* rather than the control dt, minus control and impact
    costs. Nothing ever terminates.
    """

    name, xml, frame_skip, max_episode_steps = (
        "HumanoidStandup",
        "humanoidstandup.xml",
        5,
        1000,
    )
    shape = (24, 23, 17)
    fields = ("cinert", "cvel", "qfrc_actuator", "cfrc_ext")

    def __init__(
        self,
        version=4,
        uph_cost_weight=1.0,
        ctrl_cost_weight=0.1,
        impact_cost_weight=0.5e-6,
        impact_cost_range=(-np.inf, 10.0),
        reset_noise_scale=1e-2,
        exclude_current_positions_from_observation=True,
        include_cinert_in_observation=True,
        include_cvel_in_observation=True,
        include_qfrc_actuator_in_observation=True,
        include_cfrc_ext_in_observation=True,
    ):
        self.version = version
        self.uph_cost_weight = uph_cost_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.impact_cost_weight = impact_cost_weight
        self.impact_cost_range = impact_cost_range
        self.reset_noise_scale = reset_noise_scale
        self.exclude = exclude_current_positions_from_observation
        self.include = (
            include_cinert_in_observation,
            include_cvel_in_observation,
            include_qfrc_actuator_in_observation,
            include_cfrc_ext_in_observation,
        )

    def obs_size(self, model):
        size = model.nq - 2 * int(self.exclude) + model.nv
        if self.version < 5:
            return (
                size + model.nbody * 10 + model.nbody * 6 + model.nv + model.nbody * 6
            )
        cinert, cvel, qfrc, cfrc = self.include
        size += (model.nbody - 1) * 10 * cinert
        size += (model.nbody - 1) * 6 * cvel
        size += (model.nv - 6) * qfrc
        size += (model.nbody - 1) * 6 * cfrc
        return size

    def _blocks(self, env, ids):
        if self.version < 5:
            return (
                env.f["cinert"][ids].reshape(ids.size, -1),
                env.f["cvel"][ids].reshape(ids.size, -1),
                env.f["qfrc_actuator"][ids],
                env.f["cfrc_ext"][ids].reshape(ids.size, -1),
            )
        cinert, cvel, qfrc, cfrc = self.include
        empty = np.zeros((ids.size, 0), dtype=env.dtype)
        return (
            (
                env.f["cinert"][ids][:, 1:].reshape(ids.size, -1)
                if cinert
                else empty
            ),
            (
                env.f["cvel"][ids][:, 1:].reshape(ids.size, -1)
                if cvel
                else empty
            ),
            env.f["qfrc_actuator"][ids][:, 6:] if qfrc else empty,
            (
                env.f["cfrc_ext"][ids][:, 1:].reshape(ids.size, -1)
                if cfrc
                else empty
            ),
        )

    def reset(self, env, ids):
        n, s = ids.size, self.reset_noise_scale
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-s, s, (n, self.nq))
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-s, s, (n, self.nv))

    def obs(self, env, ids=None):
        if ids is None:
            ids = np.arange(env.num_envs)
            qpos, qvel = env.qpos, env.qvel
        else:
            qpos, qvel = env.qpos[ids], env.qvel[ids]
        position = qpos[:, 2:] if self.exclude else qpos
        return np.concatenate((position, qvel, *self._blocks(env, ids)), axis=1)

    def reward(self, env, actions, ids):
        # upright speed: how high the torso is, per model timestep (not per control dt)
        upward = (
            (env.qpos[ids, 2] - 0.0) / env.model.opt.timestep * self.uph_cost_weight
        )
        quadratic_control = self.ctrl_cost_weight * np.square(env.ctrl[ids]).sum(1)
        impact = self.impact_cost_weight * np.square(env.f["cfrc_ext"][ids]).sum((1, 2))
        impact = np.clip(impact, *self.impact_cost_range)
        return upward - quadratic_control - impact + 1.0

    def terminated(self, env, ids):
        return np.zeros(ids.size, np.bool_)
