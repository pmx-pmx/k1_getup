"""Instrument a separate, unmodified runner execution for arm-motion diagnosis."""

import os
from pathlib import Path

runner = Path(os.environ.get("SIM2SIM_RUNNER", Path(__file__).with_name("sim2sim_isaaclab.py")))
trace_path = Path(os.environ["SIM2SIM_DIAGNOSTIC_TRACE"])
source = runner.read_text(encoding="utf-8")

def replace_once(old, new):
    global source
    assert source.count(old) == 1, (old, source.count(old))
    source = source.replace(old, new)

replace_once("    results: list[dict] = []", "    diagnostic_trace = []\n    results: list[dict] = []")
replace_once(
    "            all_efforts.zero_()",
    "            diagnostic_trace.append(torch.stack((q, dq, last_action, q_target, clipped_effort)).detach().cpu().numpy())\n"
    "            all_efforts.zero_()",
)
replace_once(
    "    metrics = {",
    "    np.savez_compressed(" + repr(str(trace_path)) + ", trace=np.stack(diagnostic_trace), "
    "joint_names=np.array(JOINT_NAMES), limits=training_limit_tensor.detach().cpu().numpy(), dt=PHYSICS_DT)\n"
    "    metrics = {",
)

if os.environ.get("SIM2SIM_PASSIVE_TEST") == "1":
    # Controlled diagnostic only: no policy, gravity, ground contact or root motion.
    replace_once("fix_base=False,", "fix_base=True,")
    replace_once("disable_gravity=False,", "disable_gravity=True,")
    replace_once("    actor = load_actor(checkpoint, sim.device)",
                 "    EPISODES[:] = [EpisodeSpec('passive_damping_test', (0., 0., 0.), 1.5)]\n"
                 "    actor = load_actor(checkpoint, sim.device)")
    replace_once("    dq = torch.zeros_like(q)",
                 "    dq = torch.zeros_like(q)\n    dq[:, joint_ids[5]] = 1.0")

if os.environ.get("SIM2SIM_DIAGNOSTIC_DT"):
    diagnostic_dt = float(os.environ["SIM2SIM_DIAGNOSTIC_DT"])
    assert 0 < diagnostic_dt <= .005
    diagnostic_decimation = round(.02 / diagnostic_dt)
    assert abs(diagnostic_dt * diagnostic_decimation - .02) < 1.e-9
    replace_once("PHYSICS_DT = 0.005", f"PHYSICS_DT = {diagnostic_dt!r}")
    replace_once("POLICY_DECIMATION = 4", f"POLICY_DECIMATION = {diagnostic_decimation}")

exec(compile(source, str(runner), "exec"), {"__name__": "__main__", "__file__": str(runner)})
