"""Add the `eef_pos` proprio key that GR00T's SimplerEnv client expects, on top of the OFFICIAL ManiSkill2_real2sim.

GR00T (Isaac-GR00T n1d6, gr00t/eval/sim/SimplerEnv/simpler_env.py) reads obs["agent"]["eef_pos"], which only exists in
its pinned fork (youliangtan/ManiSkill2_real2sim @ c2a9e87, agents/base_agent.py get_proprioception). This module
reproduces that fork change for the Google Robot by monkeypatching, so the official repo stays untouched:

    eef_pos = [p_tcp_in_base (3), quat_wxyz_tcp_in_base (4), 1 - gripper_closedness (1)]

with base = link_base pose and tcp = link_gripper_tcp pose (identical to the fork). Import this BEFORE creating any env
(the observation space is built from the first observation in BaseEnv.__init__). Untested on GPU (needs rendering).
"""
from collections import OrderedDict

import numpy as np
from transforms3d.quaternions import mat2quat

from mani_skill2_real2sim.agents.robots.googlerobot import GoogleRobot

_orig_get_proprioception = GoogleRobot.get_proprioception


def _eef_pos(self):
    base = self.base_link.get_pose().to_transformation_matrix()
    tcp_link = getattr(self, "_eef_patch_tcp_link", None)
    if tcp_link is None:
        tcp_link = [x for x in self.robot.get_links() if x.name == "link_gripper_tcp"][0]
        self._eef_patch_tcp_link = tcp_link
    ee = tcp_link.get_pose().to_transformation_matrix()
    ee_in_base = np.linalg.inv(base) @ ee
    return np.concatenate([ee_in_base[:3, 3], mat2quat(ee_in_base[:3, :3]), [1.0 - self.get_gripper_closedness()]])


def _get_proprioception(self):
    obs = _orig_get_proprioception(self)
    out = OrderedDict(qpos=obs.pop("qpos"), qvel=obs.pop("qvel"), eef_pos=_eef_pos(self))
    out.update(obs)  # keep controller state etc. (same key order as the fork)
    return out


GoogleRobot.get_proprioception = _get_proprioception
