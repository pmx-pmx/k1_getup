import json
import sys
from pathlib import Path

import numpy as np

for filename in sys.argv[1:]:
  data = np.load(filename)
  trace = data["trace"]
  q, dq, action, target, tau = (trace[:, i, :] for i in range(5))
  limits = data["limits"]
  dt = float(data["dt"])
  report = {"file": filename, "steps": len(q), "dt": dt, "arms": []}
  for j in range(2, 10):
    sign_flips = (
      (dq[1:, j] * dq[:-1, j] < 0) & (np.abs(dq[1:, j]) > 1) & (np.abs(dq[:-1, j]) > 1)
    )
    report["arms"].append(
      {
        "joint": str(data["joint_names"][j]),
        "range_rad": [float(q[:, j].min()), float(q[:, j].max())],
        "physical_limit_rad": limits[j].tolist(),
        "peak_speed_rad_s": float(np.abs(dq[:, j]).max()),
        "tail_peak_speed_rad_s": float(np.abs(dq[int(len(dq) * 0.8) :, j]).max()),
        "settle_peak_speed_rad_s": float(
          np.abs(dq[: min(len(dq), int(1 / dt)), j]).max()
        ),
        "peak_action_rad": float(np.abs(action[:, j]).max()),
        "target_out_of_limit_samples": int(
          ((target[:, j] < limits[j, 0]) | (target[:, j] > limits[j, 1])).sum()
        ),
        "actual_out_of_limit_over_0_05rad_samples": int(
          ((q[:, j] < limits[j, 0] - 0.05) | (q[:, j] > limits[j, 1] + 0.05)).sum()
        ),
        "torque_saturated_samples": int((np.abs(tau[:, j]) >= 13.999).sum()),
        "fast_velocity_sign_flips": int(sign_flips.sum()),
      }
    )
  if len(q) <= 200:
    report["elbow_yaw_first_steps"] = [
      {
        "time_s": k * dt,
        "q": float(q[k, 5]),
        "dq": float(dq[k, 5]),
        "tau": float(tau[k, 5]),
      }
      for k in range(min(20, len(q)))
    ]
  path = Path(filename).with_suffix(".summary.json")
  path.write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(json.dumps(report, indent=2))
