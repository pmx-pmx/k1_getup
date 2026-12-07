"""Numpy-only K1 kinematics and procedural "handover" states for the recovery policy.

A handover state is the robot's full state at the moment the fall detector hands control from
the walking / running / kicking controller to the recovery policy. Until real handover states
from your own controllers are recorded (recovery.HandoverRecorder -> bank file), they are
generated here:

  walk  single (70 %) or double support, 0-0.6 m/s
  run   single support (85 %) or flight (15 %), 0.6-1.4 m/s
  kick  single support, kicking leg in backswing / swing / follow-through, trunk leaning back
  fall  tilted 20-70 deg and falling 1-4.5 rad/s, pivoting about its lowest point

walk / run / kick states sit at the fall detector's trigger: their predicted tilt (tilt + tilt
rate * lookahead, recovery_switch.SwitchConfig) is 0.7-1.1x the mode's trigger threshold at
difficulty 0 and up to 1.7x at difficulty 1 (detector early / late), split randomly between
leaning (30-90 %, at most the hard limit) and falling speed. The training curriculum raises the
maximum difficulty (which also scales running speed). Feet that touch the ground are kept still:
the joint velocities of each planted leg are solved so that the foot has zero velocity while the
body moves over it (6-DoF leg, damped least squares). The robot is placed so that its lowest
collision point is 3 mm above the ground.

Bank format (npz), one row per state, yaw removed (heading 0), joints in `joint_names` order:
  mode (N,) int8 index into MODES (+ "bank" for external files)   difficulty (N,) float32
  root_z (N,) root height above the ground (m)                    root_quat (N, 4) wxyz
  root_lin_vel (N, 3), root_ang_vel (N, 3) world frame            joint_pos (N, J), joint_vel (N, J)
  joint_names (J,) str

Only numpy is needed (no MuJoCo, no torch), so this file can be tested anywhere.
"""

from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODES = ("walk", "run", "kick", "fall")
SIDES = ("Left", "Right")
LEG = ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
ARM = ("Shoulder_Pitch", "Shoulder_Roll", "Elbow_Pitch", "Elbow_Yaw")
FOOT_BODY = {"Left": "left_foot_link", "Right": "right_foot_link"}
CLEARANCE = 0.003  # m between the lowest collision point and the ground
PLANTED_TOL = 0.004  # m: a foot within this of the lowest point counts as planted
MAX_JOINT_VEL = 20.0  # rad/s, reject states with faster joints

try:  # single source of truth for the detector thresholds (both files are numpy-only)
  from .recovery_switch import SwitchConfig
except ImportError:  # loaded as a top-level module (tests without the package)
  from recovery_switch import SwitchConfig  # pyright: ignore[reportMissingImports]


# --- small rotation helpers (batched) ---


def quat_to_mat(q: np.ndarray) -> np.ndarray:
  """wxyz quaternion(s) (..., 4) -> rotation matrices (..., 3, 3)."""
  q = np.asarray(q, dtype=np.float64)
  q = q / np.linalg.norm(q, axis=-1, keepdims=True)
  w, x, y, z = np.moveaxis(q, -1, 0)
  return np.stack(
    [
      np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
      np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
      np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ],
    -2,
  )


def mat_to_quat(m: np.ndarray) -> np.ndarray:
  """Rotation matrices (N, 3, 3) -> wxyz quaternions (N, 4), w >= 0."""
  m = np.asarray(m, dtype=np.float64)
  tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
  q = np.zeros((m.shape[0], 4))
  # Shepperd's method, choosing the largest diagonal term for stability.
  cand = np.stack([tr, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1)
  k = np.argmax(cand, axis=-1)
  for case in range(4):
    s = k == case
    if not s.any():
      continue
    mm = m[s]
    if case == 0:
      r = np.sqrt(1.0 + tr[s]) * 2
      q[s] = np.stack(
        [
          0.25 * r,
          (mm[:, 2, 1] - mm[:, 1, 2]) / r,
          (mm[:, 0, 2] - mm[:, 2, 0]) / r,
          (mm[:, 1, 0] - mm[:, 0, 1]) / r,
        ],
        -1,
      )
    elif case == 1:
      r = np.sqrt(1.0 + mm[:, 0, 0] - mm[:, 1, 1] - mm[:, 2, 2]) * 2
      q[s] = np.stack(
        [
          (mm[:, 2, 1] - mm[:, 1, 2]) / r,
          0.25 * r,
          (mm[:, 0, 1] + mm[:, 1, 0]) / r,
          (mm[:, 0, 2] + mm[:, 2, 0]) / r,
        ],
        -1,
      )
    elif case == 2:
      r = np.sqrt(1.0 + mm[:, 1, 1] - mm[:, 0, 0] - mm[:, 2, 2]) * 2
      q[s] = np.stack(
        [
          (mm[:, 0, 2] - mm[:, 2, 0]) / r,
          (mm[:, 0, 1] + mm[:, 1, 0]) / r,
          0.25 * r,
          (mm[:, 1, 2] + mm[:, 2, 1]) / r,
        ],
        -1,
      )
    else:
      r = np.sqrt(1.0 + mm[:, 2, 2] - mm[:, 0, 0] - mm[:, 1, 1]) * 2
      q[s] = np.stack(
        [
          (mm[:, 1, 0] - mm[:, 0, 1]) / r,
          (mm[:, 0, 2] + mm[:, 2, 0]) / r,
          (mm[:, 1, 2] + mm[:, 2, 1]) / r,
          0.25 * r,
        ],
        -1,
      )
  q *= np.where(q[:, :1] < 0, -1.0, 1.0)
  return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotvec_to_mat(r: np.ndarray) -> np.ndarray:
  """Rotation vectors (N, 3) (axis * angle) -> matrices (N, 3, 3) (Rodrigues)."""
  r = np.asarray(r, dtype=np.float64)
  theta = np.linalg.norm(r, axis=-1)
  k = r / np.maximum(theta, 1e-12)[:, None]
  kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
  zero = np.zeros_like(kx)
  K = np.stack(
    [
      np.stack([zero, -kz, ky], -1),
      np.stack([kz, zero, -kx], -1),
      np.stack([-ky, kx, zero], -1),
    ],
    -2,
  )
  s, c = np.sin(theta)[:, None, None], np.cos(theta)[:, None, None]
  return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


def _axis_rot(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
  """Rotation about a fixed unit axis (3,) by angles (N,) -> (N, 3, 3)."""
  return rotvec_to_mat(np.asarray(angle)[:, None] * axis[None, :])


# --- STL bounds ---


def _stl_bbox(path: Path) -> tuple[np.ndarray, np.ndarray]:
  data = path.read_bytes()
  n = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else 0
  if len(data) == 84 + 50 * n:  # binary STL
    rec = np.frombuffer(
      data[84 : 84 + 50 * n],
      dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]),
    )
    v = rec["v"].reshape(-1, 3).astype(np.float64)
  else:  # ascii STL
    v = np.array(
      [
        [float(t) for t in line.split()[1:4]]
        for line in data.decode(errors="ignore").splitlines()
        if line.strip().startswith("vertex")
      ],
      dtype=np.float64,
    )
  return v.min(0), v.max(0)


def _box_corners(lo, hi) -> np.ndarray:
  lo, hi = np.asarray(lo, float), np.asarray(hi, float)
  return np.array(
    [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
  )


def _floats(text: str | None, default) -> np.ndarray:
  return (
    np.array([float(t) for t in text.split()])
    if text
    else np.array(default, dtype=float)
  )


# --- kinematics ---


@dataclass
class _Body:
  name: str
  parent: int
  pos: np.ndarray
  rot: np.ndarray
  joint: str | None = None
  axis: np.ndarray | None = None
  joint_pos: np.ndarray | None = None
  points: np.ndarray = field(
    default_factory=lambda: np.zeros((0, 3))
  )  # collision box corners


class K1Kinematics:
  """Forward kinematics of the K1 from its MJCF (bodies with pos/quat, hinge joints).

  Collision geoms ("*_collision") are represented by the 8 corners of their bounding box in the
  body frame (meshes: STL bounds; cylinders, spheres, capsules, boxes: their size), which is
  conservative: the robot is never placed into the ground.
  """

  def __init__(self, xml_path: str | Path):
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    meshdir = xml_path.parent / (
      compiler.get("meshdir", "") if compiler is not None else ""
    )
    meshes = {}
    for m in root.iter("mesh"):
      mesh_file = m.get("file")
      if mesh_file:
        scale = _floats(m.get("scale"), [1.0, 1.0, 1.0])
        meshes[m.get("name")] = (meshdir / mesh_file, scale)
    self.bodies: list[_Body] = []
    world = root.find("worldbody")
    if world is None:
      raise ValueError("K1 MJCF is missing worldbody")
    trunk = next(
      b
      for b in world.iter("body")
      if b.find("freejoint") is not None
      or any(j.get("type") == "free" for j in b.findall("joint"))
    )
    self._add(trunk, -1, meshes, is_root=True)
    self.index = {b.name: i for i, b in enumerate(self.bodies)}
    self.joint_body = {b.joint: i for i, b in enumerate(self.bodies) if b.joint}
    self.joint_names = [b.joint for b in self.bodies if b.joint]
    self.joint_range = {}
    for j in root.iter("joint"):
      if j.get("name") in self.joint_body and j.get("range"):
        self.joint_range[j.get("name")] = _floats(j.get("range"), [])

  def _add(self, el, parent: int, meshes, is_root: bool = False) -> None:
    pos = np.zeros(3) if is_root else _floats(el.get("pos"), [0, 0, 0])
    rot = np.eye(3) if is_root else quat_to_mat(_floats(el.get("quat"), [1, 0, 0, 0]))
    body = _Body(el.get("name"), parent, pos, rot)
    hinge = [j for j in el.findall("joint") if j.get("type", "hinge") == "hinge"]
    if hinge:
      j = hinge[0]
      body.joint = j.get("name")
      axis = _floats(j.get("axis"), [0, 0, 1])
      body.axis = axis / np.linalg.norm(axis)
      body.joint_pos = _floats(j.get("pos"), [0, 0, 0])
    pts = []
    for g in el.findall("geom"):
      if not (g.get("name") or "").endswith("_collision"):
        continue
      gtype = g.get("type", "sphere")
      size = _floats(g.get("size"), [0, 0, 0])
      if gtype == "mesh":
        path, scale = meshes[g.get("mesh")]
        lo, hi = _stl_bbox(path)
        corners = _box_corners(lo * scale, hi * scale)
      elif gtype == "cylinder":
        corners = _box_corners(
          [-size[0], -size[0], -size[1]], [size[0], size[0], size[1]]
        )
      elif gtype == "capsule":
        corners = _box_corners(
          [-size[0], -size[0], -size[1] - size[0]],
          [size[0], size[0], size[1] + size[0]],
        )
      elif gtype == "box":
        corners = _box_corners(-size[:3], size[:3])
      else:  # sphere
        corners = _box_corners([-size[0]] * 3, [size[0]] * 3)
      gpos = _floats(g.get("pos"), [0, 0, 0])
      grot = quat_to_mat(_floats(g.get("quat"), [1, 0, 0, 0]))
      pts.append(corners @ grot.T + gpos)
    if pts:
      body.points = np.concatenate(pts, 0)
    self.bodies.append(body)
    me = len(self.bodies) - 1
    for child in el.findall("body"):
      self._add(child, me, meshes)

  def fk(
    self, root_pos: np.ndarray, root_rot: np.ndarray, q: dict[str, np.ndarray]
  ) -> dict:
    """root_pos (N, 3), root_rot (N, 3, 3), q: joint name -> (N,) angles (missing = 0).
    Returns body positions / rotations (B, N, 3[, 3]) and joint axes / anchors in world."""
    n = root_pos.shape[0]
    B = len(self.bodies)
    pos = np.zeros((B, n, 3))
    rot = np.zeros((B, n, 3, 3))
    axes, anchors = {}, {}
    for i, b in enumerate(self.bodies):
      if b.parent < 0:
        pos[i], rot[i] = root_pos, root_rot
        continue
      rp, pp = rot[b.parent], pos[b.parent]
      pre = rp @ b.rot
      pos[i] = pp + np.einsum("nij,j->ni", rp, b.pos)
      if b.joint:
        assert b.axis is not None and b.joint_pos is not None
        angle = q.get(b.joint, np.zeros(n))
        rot[i] = pre @ _axis_rot(b.axis, angle)
        axes[b.joint] = np.einsum("nij,j->ni", pre, b.axis)
        anchors[b.joint] = pos[i] + np.einsum("nij,j->ni", pre, b.joint_pos)
        # rotation about an anchor that is not the body origin
        pos[i] = anchors[b.joint] - np.einsum("nij,j->ni", rot[i], b.joint_pos)
      else:
        rot[i] = pre
    return {"pos": pos, "rot": rot, "axes": axes, "anchors": anchors}

  def collision_points(self, f: dict) -> tuple[np.ndarray, np.ndarray]:
    """World collision points (N, P, 3) and the body index of each point (P,)."""
    out, owner = [], []
    for i, b in enumerate(self.bodies):
      if len(b.points):
        out.append(
          f["pos"][i][:, None, :] + np.einsum("nij,pj->npi", f["rot"][i], b.points)
        )
        owner.extend([i] * len(b.points))
    return np.concatenate(out, 1), np.array(owner)

  def chain(self, body: str) -> list[str]:
    """Joint names from the root to `body`."""
    names, i = [], self.index[body]
    while i >= 0:
      if self.bodies[i].joint:
        names.append(self.bodies[i].joint)
      i = self.bodies[i].parent
    return names[::-1]

  def jacobian(self, f: dict, point: np.ndarray, joints: list[str]) -> np.ndarray:
    """6 x k Jacobian (linear; angular) of a point (N, 3) w.r.t. the given chain joints."""
    cols = []
    for j in joints:
      a, o = f["axes"][j], f["anchors"][j]
      cols.append(np.concatenate([np.cross(a, point - o), a], -1))
    return np.stack(cols, -1)  # (N, 6, k)


# --- procedural handover states ---


def _u(rng, lo, hi, n):
  return rng.uniform(lo, hi, n)


def _sample_mode(
  mode: str,
  n: int,
  rng: np.random.Generator,
  col: dict[str, int],
  q_home: np.ndarray,
  detector: SwitchConfig,
):
  """Joint offsets / velocities, lean, root velocity and stance design for one mode."""
  J = len(q_home)
  q = np.tile(q_home, (n, 1)).astype(np.float64)
  qd = np.zeros((n, J))
  d = rng.uniform(0, 1, n)
  stance = np.zeros(
    (n, 2), dtype=bool
  )  # legs designed to be on the ground (Left, Right)
  flight = np.zeros(n, dtype=bool)

  def j(side, name):
    return col[f"{side}_{name}"]

  # arms swing, head looks around
  for s in SIDES:
    for name, amp, vamp in (
      ("Shoulder_Pitch", 0.5, 2.0),
      ("Shoulder_Roll", 0.2, 1.0),
      ("Elbow_Pitch", 0.3, 1.5),
      ("Elbow_Yaw", 0.3, 1.5),
    ):
      a = 0.8 if mode == "fall" else amp
      q[:, j(s, name)] += _u(rng, -a, a, n)
      qd[:, j(s, name)] = _u(rng, -vamp, vamp, n) * (2.0 if mode == "fall" else 1.0)
  for name in ("Head_Yaw", "Head_Pitch"):
    q[:, col[name]] += _u(rng, -0.3, 0.3, n)
    qd[:, col[name]] = _u(rng, -1.0, 1.0, n)

  lean = np.zeros((n, 3))  # rotation vector of the trunk
  speed = np.zeros(n)
  heading = np.where(
    rng.uniform(0, 1, n) < 0.6, _u(rng, -0.5, 0.5, n), _u(rng, -math.pi, math.pi, n)
  )
  fall_rate = np.zeros(n)

  def random_lean(max_deg):
    theta = np.radians(rng.uniform(0, 1, n) * max_deg)
    psi = _u(rng, -math.pi, math.pi, n)  # direction the trunk leans towards
    return np.stack([-np.sin(psi), np.cos(psi), np.zeros(n)], -1) * theta[:, None]

  def trigger_lean(mode_name):
    """Lean + falling rate whose predicted tilt is 0.7-1.1x (d = 0) .. 0.7-1.7x (d = 1) the
    detector threshold of this mode, split randomly between lean and rate."""
    thr = math.radians(
      detector.trigger_deg.get(mode_name, detector.default_trigger_deg)
    )
    pred = thr * (rng.uniform(0.7, 1.1, n) + 0.6 * d * rng.uniform(0, 1, n))
    beta = rng.uniform(0.3, 0.9, n)
    theta = np.minimum(beta * pred, math.radians(detector.hard_deg))
    rate = (pred - theta) / detector.lookahead_s
    axis = random_lean(1.0)
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9)
    return axis * theta[:, None], rate

  side = rng.integers(0, 2, n)  # stance side for single support
  if mode in ("walk", "run"):
    single = rng.uniform(0, 1, n) < (0.7 if mode == "walk" else 0.85)
    lean, fall_rate = trigger_lean(mode)
    if mode == "run":
      flight = ~single
      speed = _u(rng, 0.6, 1.0, n) + 0.4 * d * rng.uniform(0, 1, n)
      sw = (-0.8, 0.5, 0.3, 1.3, 7.0, 8.0)
    else:
      speed = _u(rng, 0.0, 0.6, n)
      sw = (-0.5, 0.35, 0.15, 0.8, 4.0, 5.0)
    for k, s in enumerate(SIDES):
      is_stance = (single & (side == k)) | (~single & ~flight)
      stance[:, k] = is_stance
      swing = ~is_stance
      # stance-like legs: small offsets; double support: one leg ahead, one behind
      hip = np.where(
        single,
        _u(rng, -0.25, 0.25, n),
        np.where(rng.uniform(0, 1, n) < 0.5, -1, 1) * _u(rng, 0, 0.3, n),
      )
      q[:, j(s, "Hip_Pitch")] += np.where(swing, _u(rng, sw[0], sw[1], n), hip)
      knee = np.where(swing, _u(rng, sw[2], sw[3], n), _u(rng, -0.15, 0.35, n))
      q[:, j(s, "Knee_Pitch")] += knee
      q[:, j(s, "Ankle_Pitch")] += np.where(
        swing,
        -0.5 * (q[:, j(s, "Hip_Pitch")] - q_home[j(s, "Hip_Pitch")] + knee)
        + _u(rng, -0.1, 0.1, n),
        _u(rng, -0.15, 0.15, n),
      )
      abduct = 1.0 if s == "Left" else -1.0
      q[:, j(s, "Hip_Roll")] += np.where(
        swing, abduct * _u(rng, -0.1, 0.15, n), _u(rng, -0.08, 0.08, n)
      )
      q[:, j(s, "Hip_Yaw")] += np.where(
        swing, _u(rng, -0.2, 0.2, n), _u(rng, -0.08, 0.08, n)
      )
      q[:, j(s, "Ankle_Roll")] += _u(rng, -0.08, 0.08, n)
      for name, vmax in (
        ("Hip_Pitch", sw[4]),
        ("Knee_Pitch", sw[5]),
        ("Ankle_Pitch", 3.0),
        ("Hip_Roll", 1.5),
        ("Hip_Yaw", 1.5),
        ("Ankle_Roll", 1.5),
      ):
        qd[:, j(s, name)] = np.where(swing, _u(rng, -vmax, vmax, n), 0.0)
  elif mode == "kick":
    speed = _u(rng, 0.0, 0.3, n)
    phase = rng.choice(3, n, p=[0.3, 0.5, 0.2])  # backswing, swing, follow-through
    lean, fall_rate = trigger_lean("kick")
    lean[:, 1] -= (
      _u(rng, 0.0, 1.0, n) * 0.15
    )  # kicking posture: trunk leans back (towards -x)
    for k, s in enumerate(SIDES):
      is_stance = side == k
      stance[:, k] = is_stance
      kick = ~is_stance
      hip = np.select(
        [phase == 0, phase == 1],
        [_u(rng, 0.1, 0.5, n), -_u(rng, 0.3, 1.1, n)],
        -_u(rng, 0.8, 1.3, n),
      )
      knee = np.select(
        [phase == 0, phase == 1],
        [_u(rng, 0.5, 1.2, n), _u(rng, 0.0, 0.6, n)],
        _u(rng, 0.0, 0.3, n),
      )
      hip_v = np.select(
        [phase == 0, phase == 1],
        [_u(rng, -2, 4, n), -_u(rng, 3, 10, n)],
        -_u(rng, 0, 3, n),
      )
      q[:, j(s, "Hip_Pitch")] += np.where(kick, hip, _u(rng, -0.15, 0.2, n))
      q[:, j(s, "Knee_Pitch")] += np.where(kick, knee, _u(rng, 0.0, 0.3, n))
      q[:, j(s, "Ankle_Pitch")] += np.where(
        kick, _u(rng, -0.3, 0.3, n), _u(rng, -0.1, 0.1, n)
      )
      abduct = 1.0 if s == "Left" else -1.0
      q[:, j(s, "Hip_Roll")] += np.where(
        kick, abduct * _u(rng, -0.05, 0.2, n), _u(rng, -0.08, 0.08, n)
      )
      q[:, j(s, "Hip_Yaw")] += np.where(
        kick, _u(rng, -0.3, 0.3, n), _u(rng, -0.05, 0.05, n)
      )
      q[:, j(s, "Ankle_Roll")] += _u(rng, -0.08, 0.08, n)
      qd[:, j(s, "Hip_Pitch")] = np.where(kick, hip_v, 0.0)
      qd[:, j(s, "Knee_Pitch")] = np.where(kick, _u(rng, -8, 8, n), 0.0)
      qd[:, j(s, "Ankle_Pitch")] = np.where(kick, _u(rng, -3, 3, n), 0.0)
  else:  # fall
    lean = random_lean(1.0)  # direction only, magnitude set below
    theta = np.radians(_u(rng, 20.0, 35.0, n) + 35.0 * d * rng.uniform(0, 1, n))
    lean = (
      lean
      / np.maximum(np.linalg.norm(lean, axis=-1, keepdims=True), 1e-9)
      * theta[:, None]
    )
    fall_rate = _u(rng, 1.0, 2.0, n) + 2.5 * d * rng.uniform(0, 1, n)
    for s in SIDES:
      for name in LEG:
        q[:, j(s, name)] += _u(rng, -0.3, 0.3, n)
        qd[:, j(s, name)] = _u(rng, -2.0, 2.0, n)

  # Stance ankles compensate part of the lean so planted feet stay (nearly) flat.
  alpha = _u(rng, 0.3, 1.0, n) if mode != "fall" else _u(rng, 0.0, 0.5, n)
  for k, s in enumerate(SIDES):
    comp = stance[:, k] | (mode == "fall")
    q[:, j(s, "Ankle_Pitch")] -= np.where(comp, alpha * lean[:, 1], 0.0)
    q[:, j(s, "Ankle_Roll")] -= np.where(comp, alpha * lean[:, 0], 0.0)

  # Root velocity: translation (relative to heading 0) + falling rotation about the lean axis.
  lean_norm = np.linalg.norm(lean, axis=-1, keepdims=True)
  rand_axis = random_lean(1.0)
  rand_axis /= np.maximum(np.linalg.norm(rand_axis, axis=-1, keepdims=True), 1e-9)
  axis = np.where(lean_norm > 1e-3, lean / np.maximum(lean_norm, 1e-9), rand_axis)
  ang_vel = axis * fall_rate[:, None]
  ang_vel[:, 2] += _u(rng, -0.5, 0.5, n)
  lin_vel = np.stack(
    [speed * np.cos(heading), speed * np.sin(heading), _u(rng, -0.1, 0.1, n)], -1
  )
  return {
    "q": q,
    "qd": qd,
    "d": d,
    "lean": lean,
    "lin_vel": lin_vel,
    "ang_vel": ang_vel,
    "stance": stance,
    "flight": flight,
  }


def _finalize(
  kin: K1Kinematics, mode: str, s: dict, rng, col, lo, hi, joint_names, clearance
):
  """Place on the ground, hold planted feet still, reject bad samples."""
  n = s["q"].shape[0]
  q = np.clip(s["q"], lo, hi)
  qd = s["qd"].copy()
  rot = rotvec_to_mat(s["lean"])
  qmap = {name: q[:, i] for i, name in enumerate(joint_names)}
  f = kin.fk(np.zeros((n, 3)), rot, qmap)
  pts, owner = kin.collision_points(f)
  zmin = pts[..., 2].min(1)
  root_z = clearance - zmin
  foot_low = {}
  for side in SIDES:
    sel = owner == kin.index[FOOT_BODY[side]]
    foot_low[side] = pts[:, sel, 2].min(1)
  planted = np.stack([foot_low[sd] - zmin < PLANTED_TOL for sd in SIDES], -1)
  ok = np.ones(n, dtype=bool)

  lin_vel, ang_vel = s["lin_vel"].copy(), s["ang_vel"].copy()
  root = np.zeros((n, 3))
  if mode == "fall":
    # Pivot about the lowest point: the contact point does not move.
    lowest = pts[np.arange(n), pts[..., 2].argmin(1)]
    lin_vel = np.cross(ang_vel, root - lowest) + _u(rng, -0.1, 0.1, (n, 3))
    planted[:] = False
  elif mode == "run":
    lift = np.where(s["flight"], _u(rng, 0.01, 0.04, n), 0.0)
    root_z += lift
    lin_vel[:, 2] = np.where(s["flight"], -_u(rng, 0.0, 0.6, n), lin_vel[:, 2])
    planted &= ~s["flight"][:, None]
    ok &= s["flight"] | (planted & s["stance"]).any(1)
  else:
    ok &= (planted & s["stance"]).any(1)

  # Feet must not overlap sideways (crude self-collision check).
  lf, rf = f["pos"][kin.index["left_foot_link"]], f["pos"][kin.index["right_foot_link"]]
  ok &= np.linalg.norm((lf - rf)[:, :2], axis=-1) > 0.09

  # Planted legs: joint velocities so that the foot does not move (damped least squares).
  for k, side in enumerate(SIDES):
    sel = planted[:, k]
    if not sel.any():
      continue
    foot = kin.index[FOOT_BODY[side]]
    p = f["pos"][foot][sel]
    joints = [f"{side}_{name}" for name in LEG]
    sub = {
      key: {jn: val[sel] for jn, val in f[key].items()} for key in ("axes", "anchors")
    }
    Jl = kin.jacobian(sub, p, joints)
    xi = np.concatenate(
      [lin_vel[sel] + np.cross(ang_vel[sel], p - root[sel]), ang_vel[sel]], -1
    )
    JJt = Jl @ np.swapaxes(Jl, 1, 2) + (0.01**2) * np.eye(6)[None]
    v = -np.einsum("nji,nj->ni", Jl, np.linalg.solve(JJt, xi[..., None])[..., 0])
    idx = np.where(sel)[0]
    for c, jn in enumerate(joints):
      qd[idx, col[jn]] = v[:, c]
  ok &= np.abs(qd).max(1) <= MAX_JOINT_VEL
  ok &= np.isfinite(qd).all(1) & np.isfinite(q).all(1)
  return {
    "q": q[ok],
    "qd": qd[ok],
    "d": s["d"][ok],
    "root_z": root_z[ok],
    "rot": rot[ok],
    "lin_vel": lin_vel[ok],
    "ang_vel": ang_vel[ok],
    "planted": planted[ok],
  }


def generate_procedural_bank(
  kin: K1Kinematics,
  joint_names: list[str],
  q_home: np.ndarray,
  joint_limits: np.ndarray,
  n_per_mode: int = 20000,
  seed: int = 0,
  modes: tuple[str, ...] = MODES,
  clearance: float = CLEARANCE,
  detector: SwitchConfig | None = None,
) -> dict[str, np.ndarray]:
  """Procedural handover states. joint_limits (J, 2) are the soft limits used for clamping;
  `detector` gives the trigger thresholds the walk / run / kick states are placed at."""
  rng = np.random.default_rng(seed)
  detector = detector or SwitchConfig()
  col = {name: i for i, name in enumerate(joint_names)}
  lo, hi = joint_limits[:, 0], joint_limits[:, 1]
  parts = []
  for mode in modes:
    got, tries = [], 0
    while sum(len(g["d"]) for g in got) < n_per_mode and tries < 20:
      tries += 1
      s = _sample_mode(
        mode, max(256, int(1.6 * n_per_mode)), rng, col, q_home, detector
      )
      got.append(_finalize(kin, mode, s, rng, col, lo, hi, joint_names, clearance))
    cat = {k: np.concatenate([g[k] for g in got], 0)[:n_per_mode] for k in got[0]}
    cat["mode"] = np.full(len(cat["d"]), MODES.index(mode), dtype=np.int8)
    parts.append(cat)
  out = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
  return {
    "mode": out["mode"],
    "difficulty": out["d"].astype(np.float32),
    "root_z": out["root_z"].astype(np.float32),
    "root_quat": mat_to_quat(out["rot"]).astype(np.float32),
    "root_lin_vel": out["lin_vel"].astype(np.float32),
    "root_ang_vel": out["ang_vel"].astype(np.float32),
    "joint_pos": out["q"].astype(np.float32),
    "joint_vel": out["qd"].astype(np.float32),
    "planted": out["planted"],
    "joint_names": np.array(joint_names),
  }


BANK_KEYS = (
  "mode",
  "difficulty",
  "root_z",
  "root_quat",
  "root_lin_vel",
  "root_ang_vel",
  "joint_pos",
  "joint_vel",
)


def save_bank(path: str | Path, bank: dict[str, np.ndarray]) -> None:
  np.savez_compressed(
    path,
    mode=bank["mode"],
    difficulty=bank["difficulty"],
    root_z=bank["root_z"],
    root_quat=bank["root_quat"],
    root_lin_vel=bank["root_lin_vel"],
    root_ang_vel=bank["root_ang_vel"],
    joint_pos=bank["joint_pos"],
    joint_vel=bank["joint_vel"],
    joint_names=bank["joint_names"],
  )


def load_bank(path: str | Path, joint_names: list[str]) -> dict[str, np.ndarray]:
  """Load a bank file and reorder its joints to `joint_names`. Missing difficulty -> 0.5,
  missing mode -> "bank" (index len(MODES))."""
  data = np.load(path, allow_pickle=False)
  names = [str(x) for x in data["joint_names"]]
  missing = set(joint_names) - set(names)
  if missing:
    raise ValueError(f"bank {path} lacks joints {sorted(missing)}")
  order = [names.index(jn) for jn in joint_names]
  n = data["root_z"].shape[0]
  return {
    "mode": data["mode"].astype(np.int8)
    if "mode" in data
    else np.full(n, len(MODES), np.int8),
    "difficulty": data["difficulty"].astype(np.float32)
    if "difficulty" in data
    else np.full(n, 0.5, np.float32),
    "root_z": data["root_z"].astype(np.float32),
    "root_quat": data["root_quat"].astype(np.float32),
    "root_lin_vel": data["root_lin_vel"].astype(np.float32),
    "root_ang_vel": data["root_ang_vel"].astype(np.float32),
    "joint_pos": data["joint_pos"][:, order].astype(np.float32),
    "joint_vel": data["joint_vel"][:, order].astype(np.float32),
  }
