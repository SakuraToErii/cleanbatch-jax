# SPDX-License-Identifier: MIT

"""The arm tasks: Reacher and Pusher.

Both compute their reward from *body positions*, and both pick a random goal at reset with a
rejection loop ("keep redrawing until the target is far enough from where it starts"), which
is why they live in their own module. The loop is vectorised here -- draw, redraw only the
simulations that were rejected -- and for one simulation that is exactly gymnasium's sequence
of draws, which is what lets the equivalence test compare them draw for draw.

Reward timing differs by version and is easy to get wrong: Reacher-v4 scores the state
*before* the step and observes the full 3d fingertip-to-target vector; Reacher-v5 scores
*after* the step and keeps only the first two components. Pusher-v5 scores after the step.
"""

from __future__ import annotations

import numpy as np

from cleanbatch.task import Task


class ReacherTask(Task):
    """gymnasium/envs/mujoco/reacher_v4.py and reacher_v5.py."""

    name, xml, frame_skip, max_episode_steps = "Reacher", "reacher.xml", 2, 50
    shape = (4, 4, 2)
    fields = (
        "xpos",
    )  # the fingertip and the target are bodies; their positions are derived

    def __init__(self, version=4, reward_dist_weight=1.0, reward_control_weight=1.0):
        self.version = version
        self.reward_dist_weight = reward_dist_weight
        self.reward_control_weight = reward_control_weight

    def bind_model(self, model):
        super().bind_model(model)
        self.fingertip = model.body("fingertip").id
        self.target = model.body("target").id

    def obs_size(self, model):
        # cos, sin of the two joints, then qpos[2:] (the target), qvel[:2], and the target error
        return 2 + 2 + (model.nq - 2) + 2 + (3 if self.version < 5 else 2)

    def offset(self, env, ids):
        """fingertip - target, the vector both the reward and (v5's) observation are built from."""
        return env.f["xpos"][ids, self.fingertip] - env.f["xpos"][ids, self.target]

    def reset(self, env, ids):
        n = ids.size
        env.qpos[ids] = self.qpos0 + env.np_random.uniform(-0.1, 0.1, (n, self.nq))
        # gymnasium's rejection loop: a goal inside a radius of 0.2 is thrown away and redrawn
        goal = env.np_random.uniform(-0.2, 0.2, (n, 2))
        rejected = np.linalg.norm(goal, axis=1) >= 0.2
        while rejected.any():
            goal[rejected] = env.np_random.uniform(-0.2, 0.2, (int(rejected.sum()), 2))
            rejected = np.linalg.norm(goal, axis=1) >= 0.2
        env.qpos[ids, -2:] = goal  # the target rides on the last two qpos
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-0.005, 0.005, (n, self.nv))
        env.qvel[ids, -2:] = 0.0

    def before_step(self, env, ids):
        if self.version < 5:  # v4 scores the state it is about to leave
            env.cache["offset"] = self.offset(env, ids)

    def obs(self, env, ids=None):
        if ids is None:
            ids = np.arange(env.num_envs)
            qpos, qvel = env.qpos, env.qvel
        else:
            qpos, qvel = env.qpos[ids], env.qvel[ids]
        theta = qpos[:, :2]
        offset = self.offset(env, ids)
        if (
            self.version >= 5
        ):  # v5 keeps only the first two components of the target error
            offset = offset[:, :2]
        return np.concatenate(
            (np.cos(theta), np.sin(theta), qpos[:, 2:], qvel[:, :2], offset),
            axis=1,
        )

    def reward(self, env, actions, ids):
        offset = env.cache["offset"] if self.version < 5 else self.offset(env, ids)
        distance = -np.linalg.norm(offset, axis=1) * self.reward_dist_weight
        control = -np.square(actions).sum(1) * self.reward_control_weight
        return distance + control

    def terminated(self, env, ids):
        return np.zeros(ids.size, np.bool_)


class PusherTask(Task):
    """gymnasium/envs/mujoco/pusher_v5.py.

    Only v5: gymnasium's own Pusher-v4 raises on mujoco>=3, so there is nothing to be equal to.
    """

    name, xml, frame_skip, max_episode_steps = "Pusher", "pusher_v5.xml", 5, 100
    shape = (11, 11, 7)
    fields = ("xpos",)

    def __init__(
        self,
        version=5,
        reward_near_weight=0.5,
        reward_dist_weight=1.0,
        reward_control_weight=0.1,
    ):
        self.version = version
        self.reward_near_weight = reward_near_weight
        self.reward_dist_weight = reward_dist_weight
        self.reward_control_weight = reward_control_weight

    def bind_model(self, model):
        super().bind_model(model)
        self.tips_arm = model.body("tips_arm").id
        self.object = model.body("object").id
        self.goal = model.body("goal").id

    def obs_size(self, model):
        return (
            7 + 7 + 3 * 3
        )  # qpos[:7], qvel[:7], then the arm tip, the object and the goal

    def positions(self, env, ids):
        xpos = env.f["xpos"][ids]
        return xpos[:, self.tips_arm], xpos[:, self.object], xpos[:, self.goal]

    def reset(self, env, ids):
        n = ids.size
        env.qpos[ids] = self.qpos0
        # gymnasium draws the object's start until it is more than 0.17 from the goal at the origin
        goal = np.zeros((n, 2))
        cylinder = np.concatenate(
            (
                env.np_random.uniform(-0.3, 0, (n, 1)),
                env.np_random.uniform(-0.2, 0.2, (n, 1)),
            ),
            axis=1,
        )
        rejected = np.linalg.norm(cylinder - goal, axis=1) <= 0.17
        while rejected.any():
            count = int(rejected.sum())
            cylinder[rejected] = np.concatenate(
                (
                    env.np_random.uniform(-0.3, 0, (count, 1)),
                    env.np_random.uniform(-0.2, 0.2, (count, 1)),
                ),
                axis=1,
            )
            rejected = np.linalg.norm(cylinder - goal, axis=1) <= 0.17
        env.qpos[ids, -4:-2] = cylinder
        env.qpos[ids, -2:] = goal
        env.qvel[ids] = self.qvel0 + env.np_random.uniform(-0.005, 0.005, (n, self.nv))
        env.qvel[ids, -4:] = 0.0

    def obs(self, env, ids=None):
        if ids is None:
            ids = np.arange(env.num_envs)
            qpos, qvel = env.qpos, env.qvel
        else:
            qpos, qvel = env.qpos[ids], env.qvel[ids]
        tips, obj, goal = self.positions(env, ids)
        return np.concatenate(
            (qpos[:, :7], qvel[:, :7], tips, obj, goal), axis=1
        )

    def reward(self, env, actions, ids):
        tips, obj, goal = self.positions(env, ids)
        near = -np.linalg.norm(obj - tips, axis=1) * self.reward_near_weight
        distance = -np.linalg.norm(obj - goal, axis=1) * self.reward_dist_weight
        control = -np.square(actions).sum(1) * self.reward_control_weight
        return distance + control + near

    def terminated(self, env, ids):
        return np.zeros(ids.size, np.bool_)
