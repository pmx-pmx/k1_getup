#!/usr/bin/env python3
"""Run the final Booster K1 recovery actor in Isaac Lab / PhysX.

The actor was trained in MjLab / MuJoCo.  This runner uses Booster's matching
22-DoF URDF on the PhysX side and the training MJCF as a reference contract.
Masses and kinematic offsets are verified before execution; training joint
limits, armatures and the complete control contract are then applied in PhysX.
It records a fixed-duration MP4 containing repeated drop and push episodes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--mjcf", type=Path, required=True, help="training MJCF contract")
parser.add_argument("--urdf", type=Path, required=True, help="matching 22-DoF PhysX asset")
parser.add_argument("--duration", type=float, default=10.0, help="simulated seconds")
parser.add_argument("--episode-seconds", type=float, default=10.0)
parser.add_argument("--settle-seconds", type=float, default=1.0)
parser.add_argument("--video", type=Path, default=None)
parser.add_argument("--video-fps", type=int, default=25)
parser.add_argument("--video-width", type=int, default=1280)
parser.add_argument("--video-height", type=int, default=720)
parser.add_argument("--metrics", type=Path, default=None)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument(
    "--self-collisions",
    action="store_true",
    help=(
        "enable PhysX self-collisions; disabled by default so this can be "
        "explicitly validated before a long recording"
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.duration <= 0.0:
    parser.error("--duration must be positive")
if args_cli.episode_seconds <= args_cli.settle_seconds:
    parser.error("--episode-seconds must exceed --settle-seconds")
if args_cli.video is not None and not args_cli.enable_cameras:
    parser.error("recording requires --enable_cameras")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import hashlib
import importlib.metadata
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.asset.importer.urdf")

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sensors.camera import Camera, CameraCfg
from isaaclab.utils import math as lab_math


PHYSICS_DT = 0.005
POLICY_DECIMATION = 4
POLICY_DT = PHYSICS_DT * POLICY_DECIMATION
OBS_DIM = 72
ACTION_DIM = 22
ACTION_CLIP = 3.0
TORSO_HEIGHT = 0.540

JOINT_NAMES = [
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
]

STANDING_POSE = [
    0.0,
    0.0,
    0.0,
    -1.4,
    0.0,
    -0.4,
    0.0,
    1.4,
    0.0,
    0.4,
    -0.2,
    0.0,
    0.0,
    0.4,
    -0.2,
    0.0,
    -0.2,
    0.0,
    0.0,
    0.4,
    -0.2,
    0.0,
]

KP = [
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    50.0,
    50.0,
    50.0,
    50.0,
    25.0,
    25.0,
    50.0,
    50.0,
    50.0,
    50.0,
    25.0,
    25.0,
]

KD = [
    1.2,
    1.2,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    4.0,
    4.0,
    4.0,
    4.0,
    2.0,
    2.0,
    4.0,
    4.0,
    4.0,
    4.0,
    2.0,
    2.0,
]

EFFORT_LIMIT = [
    6.0,
    6.0,
    14.0,
    14.0,
    14.0,
    14.0,
    14.0,
    14.0,
    14.0,
    14.0,
    40.0,
    50.0,
    36.0,
    56.0,
    36.0,
    36.0,
    40.0,
    50.0,
    36.0,
    56.0,
    36.0,
    36.0,
]

# Added joint-space inertia used by the actual training configuration.  These
# values override the URDF importer's defaults and are important during impacts.
ARMATURE = [
    0.001,
    0.001,
    0.001,
    0.001,
    0.001,
    0.001,
    0.001,
    0.001,
    0.001,
    0.001,
    0.0478125,
    0.0339552,
    0.0282528,
    0.095625,
    0.0565,
    0.0565,
    0.0478125,
    0.0339552,
    0.0282528,
    0.095625,
    0.0565,
    0.0565,
]

# Booster's official URDF uses four legacy joint spellings.  Everything else
# matches the names in the training MJCF verbatim.
URDF_JOINT_ALIASES = {
    "Head_Yaw": "AAHead_yaw",
    "Head_Pitch": "Head_pitch",
    "Left_Shoulder_Pitch": "ALeft_Shoulder_Pitch",
    "Right_Shoulder_Pitch": "ARight_Shoulder_Pitch",
}

# Reference outputs produced by the deployed ONNX (CPUExecutionProvider) for
# zero and linspace(-1, 1, 72) probes.  This guards the manual PyTorch actor
# reconstruction used because the Isaac environment's ORT package targets a
# different CUDA runtime.
ONNX_ZERO_REFERENCE = [
    -0.048986636, 0.105922081, -0.596647620, 0.563726008, -0.228376046,
    -0.188168630, -0.410401911, -0.876705050, -0.018505627, 0.292280287,
    0.313688666, 0.296509743, -0.241772592, 0.172025993, 0.019295532,
    0.046113942, 0.018567597, -0.087420680, -0.025965471, 0.204895318,
    -0.113179803, 0.135883614,
]
ONNX_LINSPACE_REFERENCE = [
    0.956717730, 0.897036314, -1.401366472, 3.051879883, -0.224718481,
    0.003685486, -0.181224823, -2.694354057, 0.475930065, 1.198239088,
    -0.110585570, 1.210735202, 0.598664939, -1.210546136, -0.010784931,
    -0.299912751, 0.446363568, 0.060106326, -0.480544537, 2.656478882,
    -0.468856454, -0.049728025,
]


class RecoveryActor(nn.Module):
    """Exact deterministic actor MLP saved in model_4998.pt."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(OBS_DIM, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, ACTION_DIM),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.mlp(observation)


def load_actor(path: Path, device: str) -> RecoveryActor:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("actor_state_dict")
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint has no actor_state_dict")
    mlp_state = {key.removeprefix("mlp."): value for key, value in state.items() if key.startswith("mlp.")}
    actor = RecoveryActor()
    actor.mlp.load_state_dict(mlp_state, strict=True)
    actor.eval().to(device)
    return actor


def verify_actor_against_onnx(actor: RecoveryActor, device: str) -> float:
    probes = (
        (torch.zeros((1, OBS_DIM), device=device), ONNX_ZERO_REFERENCE),
        (torch.linspace(-1.0, 1.0, OBS_DIM, device=device).reshape(1, OBS_DIM), ONNX_LINSPACE_REFERENCE),
    )
    max_error = 0.0
    with torch.inference_mode():
        for observation, expected_values in probes:
            actual = actor(observation).reshape(-1)
            expected = torch.tensor(expected_values, device=device)
            max_error = max(max_error, float(torch.max(torch.abs(actual - expected)).item()))
    if max_error > 5.0e-6:
        raise RuntimeError(f"PyTorch actor differs from deployed ONNX: max error={max_error:.9g}")
    return max_error


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class EpisodeSpec:
    name: str
    euler_xyz: tuple[float, float, float]
    root_height: float
    linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_axis: tuple[float, float, float] | None = None


EPISODES = [
    EpisodeSpec("back_drop", (0.0, -0.5 * math.pi, 0.0), 0.60),
    EpisodeSpec("front_drop", (0.0, 0.5 * math.pi, 0.0), 0.60),
    EpisodeSpec("left_side", (0.5 * math.pi, 0.0, 0.15), 0.60),
    EpisodeSpec("right_side", (-0.5 * math.pi, 0.0, -0.15), 0.60),
    EpisodeSpec("tumble_pitch", (0.35, 1.15, -0.25), 0.72, angular_velocity=(0.4, -0.7, 0.25)),
    EpisodeSpec("standing_push_x", (0.0, 0.0, 0.0), TORSO_HEIGHT, push_axis=(1.0, 0.0, 0.0)),
    EpisodeSpec("standing_push_y", (0.0, 0.0, 0.0), TORSO_HEIGHT, push_axis=(0.0, 1.0, 0.0)),
]


def verify_asset_parity(mjcf_path: Path, urdf_path: Path) -> dict[str, float]:
    """Verify that the PhysX URDF represents the same rigid-body tree."""
    mjcf_root = ET.parse(mjcf_path).getroot()
    urdf_root = ET.parse(urdf_path).getroot()
    mjcf_bodies = {body.get("name"): body for body in mjcf_root.findall(".//body")}
    urdf_links = {link.get("name"): link for link in urdf_root.findall("link")}

    mjcf_masses = {
        name: float(body.find("inertial").get("mass"))
        for name, body in mjcf_bodies.items()
        if body.find("inertial") is not None
    }
    urdf_masses = {
        name: float(link.find("inertial/mass").get("value"))
        for name, link in urdf_links.items()
        if link.find("inertial/mass") is not None
    }
    if set(mjcf_masses) != set(urdf_masses):
        raise RuntimeError(
            "MJCF/URDF rigid-body mismatch: "
            f"mjcf_only={sorted(set(mjcf_masses) - set(urdf_masses))}, "
            f"urdf_only={sorted(set(urdf_masses) - set(mjcf_masses))}"
        )
    max_mass_error = max(abs(mjcf_masses[name] - urdf_masses[name]) for name in mjcf_masses)

    max_origin_error = 0.0
    max_axis_error = 0.0
    revolute_count = 0
    for urdf_joint in urdf_root.findall("joint"):
        if urdf_joint.get("type") != "revolute":
            continue
        revolute_count += 1
        child_name = urdf_joint.find("child").get("link")
        if child_name not in mjcf_bodies:
            raise RuntimeError(f"URDF child link is absent from MJCF: {child_name}")
        mjcf_body = mjcf_bodies[child_name]
        mjcf_joint = mjcf_body.find("joint")
        if mjcf_joint is None:
            raise RuntimeError(f"MJCF body has no joint: {child_name}")
        urdf_origin = np.fromstring(urdf_joint.find("origin").get("xyz"), sep=" ")
        mjcf_origin = np.fromstring(mjcf_body.get("pos", "0 0 0"), sep=" ")
        urdf_axis = np.fromstring(urdf_joint.find("axis").get("xyz"), sep=" ")
        mjcf_axis = np.fromstring(mjcf_joint.get("axis"), sep=" ")
        max_origin_error = max(max_origin_error, float(np.max(np.abs(urdf_origin - mjcf_origin))))
        max_axis_error = max(max_axis_error, float(np.max(np.abs(urdf_axis - mjcf_axis))))

    if revolute_count != ACTION_DIM:
        raise RuntimeError(f"expected {ACTION_DIM} URDF revolute joints, got {revolute_count}")
    if max_mass_error > 1.0e-8 or max_origin_error > 1.0e-8 or max_axis_error > 1.0e-8:
        raise RuntimeError(
            "MJCF/URDF parity check failed: "
            f"mass={max_mass_error:.3g}, origin={max_origin_error:.3g}, axis={max_axis_error:.3g}"
        )
    return {
        "total_mass_kg": sum(mjcf_masses.values()),
        "max_link_mass_error_kg": max_mass_error,
        "max_joint_origin_error_m": max_origin_error,
        "max_joint_axis_error": max_axis_error,
    }


def read_training_joint_limits(mjcf_path: Path) -> list[list[float]]:
    root = ET.parse(mjcf_path).getroot()
    ranges = {
        joint.get("name"): [float(value) for value in joint.get("range").split()]
        for joint in root.findall(".//joint")
        if joint.get("name") in JOINT_NAMES
    }
    missing = [name for name in JOINT_NAMES if name not in ranges]
    if missing:
        raise RuntimeError(f"training MJCF lacks joint limits for {missing}")
    return [ranges[name] for name in JOINT_NAMES]


def make_robot(urdf_path: Path) -> Articulation:
    spawn = sim_utils.UrdfFileCfg(
        asset_path=str(urdf_path),
        fix_base=False,
        self_collision=args_cli.self_collisions,
        merge_fixed_joints=True,
        collider_type="convex_hull",
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0,
                damping=0.0,
            ),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=args_cli.self_collisions,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
            sleep_threshold=0.0,
            stabilization_threshold=0.0,
        ),
    )
    cfg = ArticulationCfg(
        prim_path="/World/K1",
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.65), joint_pos={".*": 0.0}),
        actuators={
            "effort": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit_sim=1000.0,
                velocity_limit_sim=100.0,
                stiffness=0.0,
                damping=0.0,
                armature=0.0,
            )
        },
    )
    return Articulation(cfg)


def make_camera() -> Camera:
    cfg = CameraCfg(
        prim_path="/World/CameraSensor",
        update_period=0.0,
        height=args_cli.video_height,
        width=args_cli.video_width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0,
            focus_distance=3.0,
            horizontal_aperture=22.0,
            clipping_range=(0.05, 100.0),
        ),
    )
    return Camera(cfg)


def resolve_joint_ids(robot: Articulation) -> torch.Tensor:
    name_to_id = {name: index for index, name in enumerate(robot.joint_names)}
    resolved_names = [URDF_JOINT_ALIASES.get(name, name) for name in JOINT_NAMES]
    missing = [name for name in resolved_names if name not in name_to_id]
    extra = [name for name in robot.joint_names if name not in resolved_names]
    if missing or extra or robot.num_joints != ACTION_DIM:
        raise RuntimeError(
            f"joint contract mismatch: missing={missing}, extra={extra}, "
            f"sim_joint_count={robot.num_joints}"
        )
    return torch.tensor([name_to_id[name] for name in resolved_names], device=robot.device, dtype=torch.long)


def reset_episode(
    robot: Articulation,
    joint_ids: torch.Tensor,
    spec: EpisodeSpec,
    episode_index: int,
    rng: np.random.Generator,
) -> None:
    device = robot.device
    quat = lab_math.quat_from_euler_xyz(
        torch.tensor([spec.euler_xyz[0]], device=device),
        torch.tensor([spec.euler_xyz[1]], device=device),
        torch.tensor([spec.euler_xyz[2]], device=device),
    )[0]
    root_pose = robot.data.default_root_state[:, :7].clone()
    root_pose[0, :3] = torch.tensor([0.0, 0.0, spec.root_height], device=device)
    root_pose[0, 3:7] = quat
    root_velocity = torch.zeros((1, 6), device=device)
    root_velocity[0, :3] = torch.tensor(spec.linear_velocity, device=device)
    root_velocity[0, 3:] = torch.tensor(spec.angular_velocity, device=device)

    q = robot.data.default_joint_pos.clone()
    dq = torch.zeros_like(q)
    standing = torch.tensor(STANDING_POSE, device=device)
    q[:, joint_ids] = standing
    if spec.push_axis is None:
        offsets = rng.uniform(-0.12, 0.12, size=ACTION_DIM).astype(np.float32)
        offsets[:2] *= 0.25
        offsets[10:] *= 0.55
        q[:, joint_ids] += torch.from_numpy(offsets).to(device)

    limits = robot.data.joint_pos_limits[0, joint_ids]
    q[:, joint_ids] = torch.maximum(torch.minimum(q[:, joint_ids], limits[:, 1] - 0.01), limits[:, 0] + 0.01)
    robot.write_root_pose_to_sim(root_pose)
    robot.write_root_velocity_to_sim(root_velocity)
    robot.write_joint_state_to_sim(q, dq)
    robot.reset()
    print(
        f"[SIM2SIM] episode={episode_index + 1} mode={spec.name} "
        f"root_z={spec.root_height:.3f}",
        flush=True,
    )


def draw_overlay(
    frame_rgb: np.ndarray,
    sim_time: float,
    episode_index: int,
    episode_time: float,
    spec: EpisodeSpec,
    height: float,
    upright: bool,
    policy_active: bool,
    action_abs_max: float,
    effort_clip_count: int,
) -> np.ndarray:
    frame = cv2.cvtColor(frame_rgb[..., :3], cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(overlay, (18, 16), (790, 150), (8, 12, 18), -1)
    frame = cv2.addWeighted(overlay, 0.64, frame, 0.36, 0.0)
    lines = [
        "Booster K1 Recovery | MuJoCo policy -> Isaac Sim / PhysX (22-DoF URDF)",
        f"model_4998 | t={sim_time:6.1f}s | episode={episode_index + 1} | {spec.name}",
        f"episode_t={episode_time:4.1f}s | policy={'ACTIVE' if policy_active else 'SETTLE'} "
        f"| trunk_z={height:.3f}m | upright={upright}",
        f"max|action|={action_abs_max:.3f} | cumulative effort clips={effort_clip_count}",
    ]
    for line_index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (34, 45 + line_index * 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


def main() -> None:
    checkpoint = args_cli.checkpoint.resolve()
    mjcf = args_cli.mjcf.resolve()
    urdf = args_cli.urdf.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not mjcf.is_file():
        raise FileNotFoundError(mjcf)
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != "a8eeb99b1f75ed1edfd6258f758bce5cba1752a5765d672dc8ae4f98f6ee9cb6":
        raise RuntimeError(f"unexpected checkpoint SHA-256: {checkpoint_hash}")
    asset_parity = verify_asset_parity(mjcf, urdf)
    training_joint_limits = read_training_joint_limits(mjcf)
    urdf_hash = sha256(urdf)

    render_stride = round(1.0 / (PHYSICS_DT * args_cli.video_fps))
    if args_cli.video is not None and abs(render_stride * PHYSICS_DT - 1.0 / args_cli.video_fps) > 1.0e-9:
        raise RuntimeError("video FPS must divide the 200 Hz physics rate exactly")

    sim_cfg = sim_utils.SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=1,
        device=args_cli.device,
        gravity=(0.0, 0.0, -9.81),
    )
    sim_cfg.physx.solver_type = 1
    sim_cfg.physx.enable_enhanced_determinism = True
    sim = sim_utils.SimulationContext(sim_cfg)

    ground = sim_utils.GroundPlaneCfg(
        size=(20.0, 20.0),
        color=(0.18, 0.20, 0.23),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=args_cli.friction,
            dynamic_friction=args_cli.friction,
            restitution=0.0,
        ),
    )
    ground.func("/World/Ground", ground)
    light = sim_utils.DomeLightCfg(intensity=2400.0, color=(0.85, 0.88, 1.0))
    light.func("/World/DomeLight", light)
    key_light = sim_utils.DistantLightCfg(intensity=1200.0, color=(1.0, 0.88, 0.76), angle=25.0)
    key_light.func("/World/KeyLight", key_light, translation=(2.0, -2.0, 4.0))

    robot = make_robot(urdf)
    camera = make_camera() if args_cli.video is not None else None
    sim.reset()
    joint_ids = resolve_joint_ids(robot)
    training_limit_tensor = torch.tensor(training_joint_limits, device=robot.device)
    all_joint_limits = robot.data.joint_pos_limits.clone()
    all_joint_limits[0, joint_ids] = training_limit_tensor
    robot.write_joint_position_limit_to_sim(all_joint_limits)
    all_armatures = robot.data.joint_armature.clone()
    all_armatures[0, joint_ids] = torch.tensor(ARMATURE, device=robot.device)
    robot.write_joint_armature_to_sim(all_armatures)
    robot.write_joint_friction_coefficient_to_sim(
        0.0,
        joint_dynamic_friction_coeff=0.0,
        joint_viscous_friction_coeff=0.0,
    )
    trunk_ids = [index for index, name in enumerate(robot.body_names) if name.lower() == "trunk"]
    if len(trunk_ids) != 1:
        raise RuntimeError(f"expected one Trunk body, got body_names={robot.body_names}")
    trunk_id = trunk_ids[0]

    print(f"[SIM2SIM] Isaac Lab device={sim.device}", flush=True)
    print(f"[SIM2SIM] imported joints={robot.joint_names}", flush=True)
    print(f"[SIM2SIM] imported bodies={robot.body_names}", flush=True)
    print(f"[SIM2SIM] policy joint ids={joint_ids.tolist()}", flush=True)
    print(f"[SIM2SIM] MJCF/URDF parity={asset_parity}", flush=True)
    print(f"[SIM2SIM] PhysX self-collisions={args_cli.self_collisions}", flush=True)

    actor = load_actor(checkpoint, sim.device)
    actor_onnx_error = verify_actor_against_onnx(actor, sim.device)
    with torch.inference_mode():
        zero_output = actor(torch.zeros((1, OBS_DIM), device=sim.device))[0]
    print(
        f"[SIM2SIM] actor zero probe min={zero_output.min().item():.9f} "
        f"max={zero_output.max().item():.9f}",
        flush=True,
    )
    print(f"[SIM2SIM] actor/ONNX probe max_abs_error={actor_onnx_error:.9g}", flush=True)

    camera_position: torch.Tensor | None = None
    camera_target: torch.Tensor | None = None
    if camera is not None:
        camera_position = torch.tensor([[3.0, 3.0, 1.75]], device=sim.device)
        camera_target = torch.tensor([[0.0, 0.0, 0.70]], device=sim.device)
        camera.set_world_poses_from_view(camera_position, camera_target)

    writer: cv2.VideoWriter | None = None
    video_path: Path | None = None
    if args_cli.video is not None:
        video_path = args_cli.video.resolve()
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(args_cli.video_fps),
            (args_cli.video_width, args_cli.video_height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"failed to open video writer: {video_path}")

    rng = np.random.default_rng(args_cli.seed)
    standing = torch.tensor(STANDING_POSE, device=sim.device)
    kp = torch.tensor(KP, device=sim.device)
    kd = torch.tensor(KD, device=sim.device)
    effort_limit = torch.tensor(EFFORT_LIMIT, device=sim.device)
    last_action = torch.zeros(ACTION_DIM, device=sim.device)
    q_target = standing.clone()
    all_efforts = torch.zeros((1, robot.num_joints), device=sim.device)
    zero_force = torch.zeros((1, 1, 3), device=sim.device)

    total_steps = int(round(args_cli.duration / PHYSICS_DT))
    episode_steps = int(round(args_cli.episode_seconds / PHYSICS_DT))
    settle_steps = int(round(args_cli.settle_seconds / PHYSICS_DT))
    episode_index = -1
    spec = EPISODES[0]
    action_abs_max = 0.0
    effort_clip_count = 0
    target_limit_count = 0
    results: list[dict] = []
    episode_result: dict | None = None
    wall_start = time.perf_counter()

    try:
        for step in range(total_steps):
            if not simulation_app.is_running():
                break
            episode_step = step % episode_steps
            if episode_step == 0:
                if episode_result is not None:
                    results.append(episode_result)
                episode_index += 1
                spec = EPISODES[episode_index % len(EPISODES)]
                reset_episode(robot, joint_ids, spec, episode_index, rng)
                last_action.zero_()
                q_target.copy_(robot.data.joint_pos[0, joint_ids])
                episode_result = {
                    "episode": episode_index + 1,
                    "mode": spec.name,
                    "first_upright_s": None,
                    "min_trunk_height_m": 999.0,
                    "final_trunk_height_m": None,
                    "final_upright": False,
                    "max_orientation_error": 0.0,
                    "push_force_n": 150.0 if spec.push_axis is not None else None,
                    "fell_after_push": False if spec.push_axis is not None else None,
                    "first_recovered_after_push_s": None,
                    "min_trunk_height_after_push_m": None,
                    "max_abs_action": 0.0,
                    "effort_clip_count": 0,
                }

            episode_time = episode_step * PHYSICS_DT
            q = robot.data.joint_pos[0, joint_ids]
            dq = robot.data.joint_vel[0, joint_ids]
            policy_active = episode_step >= settle_steps

            if not policy_active:
                q_target.copy_(q)
            elif episode_step % POLICY_DECIMATION == 0:
                observation = torch.cat(
                    (
                        robot.data.root_ang_vel_b[0],
                        robot.data.projected_gravity_b[0],
                        q - standing,
                        dq * 0.1,
                        last_action,
                    )
                ).reshape(1, OBS_DIM)
                if not torch.isfinite(observation).all():
                    raise RuntimeError("non-finite actor observation")
                with torch.inference_mode():
                    action = actor(observation).reshape(-1).clamp(-ACTION_CLIP, ACTION_CLIP)
                if not torch.isfinite(action).all():
                    raise RuntimeError("non-finite actor action")
                last_action.copy_(action)
                q_target.copy_(q + action)
                action_abs_max = max(action_abs_max, float(action.abs().max().item()))
                episode_result["max_abs_action"] = max(
                    episode_result["max_abs_action"], float(action.abs().max().item())
                )

            requested_effort = kp * (q_target - q) - kd * dq
            clipped_effort = torch.maximum(torch.minimum(requested_effort, effort_limit), -effort_limit)
            new_clips = int(torch.count_nonzero(clipped_effort != requested_effort).item())
            effort_clip_count += new_clips
            episode_result["effort_clip_count"] += new_clips
            joint_limits = robot.data.joint_pos_limits[0, joint_ids]
            target_limit_count += int(
                torch.count_nonzero((q_target < joint_limits[:, 0]) | (q_target > joint_limits[:, 1])).item()
            )
            all_efforts.zero_()
            all_efforts[0, joint_ids] = clipped_effort
            robot.set_joint_effort_target(all_efforts)

            force = zero_force
            if spec.push_axis is not None and 2.20 <= episode_time < 2.40:
                force = torch.tensor([[spec.push_axis]], device=sim.device) * 150.0
            robot.permanent_wrench_composer.set_forces_and_torques(
                force,
                zero_force,
                body_ids=[trunk_id],
                is_global=True,
            )
            robot.write_data_to_sim()

            should_render = writer is not None and step % render_stride == 0
            if should_render:
                # Follow horizontal drift without changing the viewing angle.  A
                # fixed camera loses unstable policies precisely when their
                # failure is most useful to inspect.
                assert camera is not None and camera_position is not None and camera_target is not None
                tracked_xy = (
                    torch.zeros(2, device=sim.device)
                    if episode_step == 0
                    else robot.data.root_link_pos_w[0, :2]
                )
                camera_position[0, 0] = tracked_xy[0] + 3.0
                camera_position[0, 1] = tracked_xy[1] + 3.0
                camera_target[0, :2] = tracked_xy
                camera.set_world_poses_from_view(camera_position, camera_target)
            sim.step(render=should_render)
            robot.update(PHYSICS_DT)

            gravity = robot.data.projected_gravity_b[0]
            orientation_error = float(torch.sum((gravity - torch.tensor([0.0, 0.0, -1.0], device=sim.device)) ** 2).item())
            height = float(robot.data.root_link_pos_w[0, 2].item())
            upright = orientation_error < 0.05 and height > TORSO_HEIGHT - 0.02
            episode_result["min_trunk_height_m"] = min(episode_result["min_trunk_height_m"], height)
            episode_result["final_trunk_height_m"] = height
            episode_result["final_upright"] = upright
            episode_result["max_orientation_error"] = max(
                episode_result["max_orientation_error"], orientation_error
            )
            if policy_active and upright and episode_result["first_upright_s"] is None:
                episode_result["first_upright_s"] = round(episode_time - args_cli.settle_seconds, 3)
            if spec.push_axis is not None and episode_time >= 2.20:
                after_push_min = episode_result["min_trunk_height_after_push_m"]
                episode_result["min_trunk_height_after_push_m"] = (
                    height if after_push_min is None else min(after_push_min, height)
                )
                if not upright:
                    episode_result["fell_after_push"] = True
                elif (
                    episode_result["fell_after_push"]
                    and episode_result["first_recovered_after_push_s"] is None
                ):
                    episode_result["first_recovered_after_push_s"] = round(episode_time - 2.20, 3)

            if writer is not None and should_render:
                camera.update(render_stride * PHYSICS_DT)
                rgb = camera.data.output.get("rgb")
                if rgb is None or rgb.numel() == 0:
                    raise RuntimeError("camera produced no RGB frame")
                frame = rgb[0].detach().cpu().numpy()
                frame = draw_overlay(
                    frame,
                    step * PHYSICS_DT,
                    episode_index,
                    episode_time,
                    spec,
                    height,
                    upright,
                    policy_active,
                    action_abs_max,
                    effort_clip_count,
                )
                writer.write(frame)

            if step % int(round(5.0 / PHYSICS_DT)) == 0:
                elapsed_wall = time.perf_counter() - wall_start
                print(
                    f"[SIM2SIM] t={step * PHYSICS_DT:.1f}/{args_cli.duration:.1f}s "
                    f"mode={spec.name} z={height:.3f} upright={upright} "
                    f"wall={elapsed_wall:.1f}s",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.release()

    if episode_result is not None:
        results.append(episode_result)
    completed_steps = min(total_steps, step + 1)
    wall_seconds = time.perf_counter() - wall_start
    metrics = {
        "engine": "Isaac Sim / PhysX",
        "isaac_sim_version": importlib.metadata.version("isaacsim"),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "actor_vs_onnx_max_abs_error": actor_onnx_error,
        "mjcf": str(mjcf),
        "mjcf_sha256": sha256(mjcf),
        "urdf": str(urdf),
        "urdf_sha256": urdf_hash,
        "asset_parity": asset_parity,
        "physx_self_collisions": args_cli.self_collisions,
        "physics_dt_s": PHYSICS_DT,
        "policy_dt_s": POLICY_DT,
        "simulated_seconds": completed_steps * PHYSICS_DT,
        "wall_seconds": wall_seconds,
        "video": str(video_path) if video_path is not None else None,
        "video_fps": args_cli.video_fps if video_path is not None else None,
        "frames_expected": completed_steps // render_stride if video_path is not None else 0,
        "camera_tracking": "trunk_xy" if video_path is not None else None,
        "max_abs_action": action_abs_max,
        "effort_clip_count": effort_clip_count,
        "target_outside_limit_count": target_limit_count,
        "episodes": results,
    }
    metrics_path = args_cli.metrics
    if metrics_path is None:
        metrics_path = (video_path.with_suffix(".json") if video_path is not None else Path("sim2sim_metrics.json"))
    metrics_path = metrics_path.resolve()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[SIM2SIM] COMPLETE metrics={metrics_path}", flush=True)
    if video_path is not None:
        print(f"[SIM2SIM] VIDEO={video_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
