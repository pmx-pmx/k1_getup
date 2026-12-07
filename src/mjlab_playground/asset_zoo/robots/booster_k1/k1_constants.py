"""Booster K1 constants for the getup task.

Model: k1.xml and meshes copied from booster_mjlab
(https://github.com/IntelligentRoboticsLab/booster_mjlab, Apache-2.0), serial-ankle variant.

PD gains and torque limits follow the parameters B-Human runs their fast K1 getup policy
(K1_fast.onnx) with on the real robot: the "low" set of
IsaacGymRL/pre-trained/motorParameters_k1.cfg (https://github.com/bhuman/MachineLearning,
Apache-2.0). GetUpEngine.cpp switches to torque control with JointStiffnessMapping::low for the
first (fast) getup attempt; the "regular" set (80/40/...) belongs to their slow keyframe getup.
  head 10 / 1.2, arms 10 / 1.0, hips + knees 50 / 4, ankles 25 / 2.
Torque limit per joint = min(motor peak torque from booster_mjlab, B-Human maxTorque).
Not modelled: B-Human's extra "dDamping" values (0.5 arms, 1.0 legs) whose use is not visible in
the published code.
Armature (reflected inertia) values come from booster_mjlab.

The sim gains must match what the real robot runs during getup, otherwise the policy will
not transfer. Change them here (and only here) if your deployment controller differs.
"""

from pathlib import Path
from typing import TypedDict

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

K1_XML: Path = Path(__file__).parent / "xmls" / "k1.xml"
assert K1_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(K1_XML))


##
# Actuator config.
##


# Optional command latency in physics steps (sim timestep 5 ms). 0 disables it.
# booster_mjlab uses 2..8 for its deployed K1 policies; start lower for getup and
# raise it once the policy works, or set it from a measurement of the real robot.
class _DelaySettings(TypedDict):
  delay_min_lag: int
  delay_max_lag: int
  delay_hold_prob: float


DELAY: _DelaySettings = {
  "delay_min_lag": 0,
  "delay_max_lag": 4,
  "delay_hold_prob": 0.3,
}

K1_ACTUATOR_HEAD = BuiltinPositionActuatorCfg(
  target_names_expr=("Head_Yaw", "Head_Pitch"),
  stiffness=10.0,
  damping=1.2,
  effort_limit=6.0,  # motor 6.0, B-Human 7
  armature=0.001,
  **DELAY,
)

K1_ACTUATOR_ARM = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_Shoulder_Pitch",
    ".*_Shoulder_Roll",
    ".*_Elbow_Pitch",
    ".*_Elbow_Yaw",
  ),
  stiffness=10.0,
  damping=1.0,
  effort_limit=14.0,  # motor 14, B-Human 14
  armature=0.001,
  **DELAY,
)

K1_ACTUATOR_HIP_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Hip_Pitch",),
  stiffness=50.0,
  damping=4.0,
  effort_limit=40.0,  # motor 68, B-Human 40
  armature=0.0478125,
  **DELAY,
)

K1_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Hip_Roll",),
  stiffness=50.0,
  damping=4.0,
  effort_limit=50.0,  # motor 76, B-Human 50
  armature=0.0339552,
  **DELAY,
)

K1_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Hip_Yaw",),
  stiffness=50.0,
  damping=4.0,
  effort_limit=36.0,  # motor 38.3, B-Human 36
  armature=0.0282528,
  **DELAY,
)

K1_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Knee_Pitch",),
  stiffness=50.0,
  damping=4.0,
  effort_limit=56.0,  # motor 112, B-Human 56
  armature=0.095625,
  **DELAY,
)

K1_ACTUATOR_ANKLE_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Ankle_Pitch",),
  stiffness=25.0,
  damping=2.0,
  effort_limit=36.0,  # motor 38.3, B-Human 36
  armature=0.0565056,  # parallel linkage: 2 x E4310
  **DELAY,
)

K1_ACTUATOR_ANKLE_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Ankle_Roll",),
  stiffness=25.0,
  damping=2.0,
  effort_limit=36.0,  # motor 38.3, B-Human 36
  armature=0.0565056,
  **DELAY,
)

##
# Keyframes.
##

# Standing pose = B-Human fast getup offset (GetUpEngine.cpp, offsetFast).
# Trunk height 0.544 m computed by forward kinematics with the foot collision meshes
# touching the floor (same method gives 0.518 m for booster_mjlab's home pose,
# which booster_mjlab sets to 0.5125 m).
STANDING_TRUNK_HEIGHT = 0.544
STANDING_HEAD_HEIGHT = 0.792  # Head_2 body origin at the same pose

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, STANDING_TRUNK_HEIGHT + 0.002),
  joint_pos={
    "Left_Shoulder_Roll": -1.4,
    "Left_Elbow_Yaw": -0.4,
    "Right_Shoulder_Roll": 1.4,
    "Right_Elbow_Yaw": 0.4,
    ".*_Hip_Pitch": -0.2,
    ".*_Knee_Pitch": 0.4,
    ".*_Ankle_Pitch": -0.2,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")
_foot_regex = r"^(left|right)_foot_collision$"

# All collision geoms collide with the ground and with each other (self collision is
# penalized in the task). Feet use full friction, other parts 0.6 (as in the T1 task).
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  solref=(0.01, 1),
  condim=3,
  friction={_foot_regex: (1.0,), ".*_collision": (0.6,)},
  priority=1,
)

##
# Final config.
##

K1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    K1_ACTUATOR_HEAD,
    K1_ACTUATOR_ARM,
    K1_ACTUATOR_HIP_PITCH,
    K1_ACTUATOR_HIP_ROLL,
    K1_ACTUATOR_HIP_YAW,
    K1_ACTUATOR_KNEE,
    K1_ACTUATOR_ANKLE_PITCH,
    K1_ACTUATOR_ANKLE_ROLL,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_k1_robot_cfg() -> EntityCfg:
  """Get a fresh K1 robot configuration instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=K1_ARTICULATION,
  )


# Joint order of the MJCF, i.e. the order of joint observations and actions of the policy.
# The deployment code must feed/read joints in exactly this order.
K1_JOINT_ORDER: tuple[str, ...] = (
  "Head_Yaw",
  "Head_Pitch",
  "Left_Shoulder_Pitch",
  "Left_Shoulder_Roll",
  "Left_Elbow_Pitch",
  "Left_Elbow_Yaw",
  "Right_Shoulder_Pitch",
  "Right_Shoulder_Roll",
  "Right_Elbow_Pitch",
  "Right_Elbow_Yaw",
  "Left_Hip_Pitch",
  "Left_Hip_Roll",
  "Left_Hip_Yaw",
  "Left_Knee_Pitch",
  "Left_Ankle_Pitch",
  "Left_Ankle_Roll",
  "Right_Hip_Pitch",
  "Right_Hip_Roll",
  "Right_Hip_Yaw",
  "Right_Knee_Pitch",
  "Right_Ankle_Pitch",
  "Right_Ankle_Roll",
)
