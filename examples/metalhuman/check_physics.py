"""Acceptance tests for the two compiled variants. See STAGE1.md for limits."""

import argparse
import io
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

from check_tree import check_tree

DT = 0.002
CASES = {"drop": 500, "swing": 1000, "slide": 300, "motor": 750}
TARGET = np.array([0.7, -0.2, 0.15])
SOFT = 'solref="0.004 2" solimp="0.99 0.99 0.001"'
LIMIT = 'solreflimit="0.004 2" solimplimit="0.99 0.99 0.001"'


def model(case):
    """Independent MJCF. Let MuJoCo infer capsule inertia from mass and endpoints."""
    if case in ("drop", "slide"):
        a, r, z = (0.23, 0.075, 1.25) if case == "drop" else (0.22, 0.05, 0.05)
        joint = "<freejoint/>"
        ends = f"{-0.8*a} {-0.6*a} 0 {0.8*a} {0.6*a} 0"
        mass = 3
    else:
        r, z, mass = 0.05, 1.2, 2
        ends = "0 0 0 0 0 -0.72"
        if case == "swing":
            joint = '<joint axis="0.6 0.8 0"/>'
        else:
            axes = ("1 0 0", "0 1 0", "0 0 1")
            joint = "".join(f'<joint axis="{axis}" armature="0.04" '
                            f'range="{-stop} {stop}" {LIMIT}/>'
                            for axis, stop in zip(axes, (0.35, 0.6, 0.6)))
    return mj.MjModel.from_xml_string(f"""
        <mujoco>
          <compiler angle="radian"/>
          <option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>
          <default><geom friction="0.55 0 0" condim="3" {SOFT}/></default>
          <worldbody>
            <geom type="plane" size="0 0 0.1"/>
            <body pos="0 0 {z}">
              {joint}
              <geom type="capsule" mass="{mass}" size="{r}" fromto="{ends}"/>
            </body>
          </worldbody>
        </mujoco>""")


def reference(case):
    m = model(case)
    d = mj.MjData(m)
    if case == "swing":
        d.qpos[0] = 0.9
    if case == "slide":
        d.qvel[:2] = (1.6, 1.2)
    trace = np.zeros((CASES[case], 13))
    wrench = np.zeros(6)
    for k, row in enumerate(trace):
        if case == "motor":
            d.qfrc_applied[:] = np.clip(40 * (TARGET - d.qpos) - 6 * d.qvel, -20, 20)
        mj.mj_step(m, d)
        if case in ("drop", "slide"):
            row[:3] = d.qpos[:3]
            row[3:6] = d.qvel[:3]
        else:
            row[2] = 1.2
            row[6:6 + m.nq] = d.qpos
            row[9:9 + m.nv] = d.qvel
        for i in range(d.ncon):
            mj.mj_contactForce(m, d, i, wrench)
            row[12] += DT * wrench[0]
        if abs(d.time - (k + 1) * DT) > 1e-9 or any(w.number for w in d.warning):
            raise RuntimeError(f"MuJoCo instability in {case} at step {k + 1}")
    if not np.isfinite(trace).all():
        raise ValueError(f"non-finite MuJoCo {case}")
    return trace


def run(backend, case=None):
    args = ["./build/physics", backend]
    expected = sum(CASES.values())
    if case:
        args.append(str(list(CASES).index(case)))
        expected = CASES[case]
    output = subprocess.check_output(args, text=True)
    Path(f"build/{backend}.csv").write_text(output)
    data = np.loadtxt(io.StringIO(output), delimiter=",")
    if data.shape != (expected, 15) or not np.isfinite(data).all():
        raise ValueError(f"incomplete or non-finite {backend} output")
    traces = {}
    for i, (name, n) in enumerate(CASES.items()):
        if case and name != case:
            continue
        trial = data[data[:, 0] == i]
        np.testing.assert_array_equal(trial[:, 1], np.arange(1, n + 1))
        traces[name] = trial[:, 2:]
    return traces


def compare(name, trial, ref):
    checks = {}

    def check(key, value, lo=0, hi=None):
        x = float(value)
        ok = bool(np.isfinite(x) and lo <= x and (hi is None or x <= hi))
        checks[key] = dict(value=x, minimum=lo, maximum=hi, passed=ok)

    if name in ("drop", "slide"):
        contacts = [np.flatnonzero(t[:, 12] > 0) for t in (trial, ref)]
        check("both_contact", all(len(frames) for frames in contacts), 1)
    if name == "drop":
        dz = np.abs(trial[:, 2] - ref[:, 2])
        check("flight_z_max_m", dz[:225].max(), hi=0.001)
        check("flight_vz_max_m_s", np.abs(trial[:225, 5] - ref[:225, 5]).max(), hi=0.01)
        if all(len(frames) for frames in contacts):
            check("impact_time_error_s", abs(contacts[0][0] - contacts[1][0]) * DT, hi=0.004)
        check("z_max_m", dz.max(), hi=0.015)
        check("z_final_m", dz[-1], hi=0.002)
    if name == "swing":
        check("angle_max_rad", np.abs(trial[:, 6] - ref[:, 6]).max(), hi=0.01)
        check("omega_max_rad_s", np.abs(trial[:, 9] - ref[:, 9]).max(), hi=0.05)
    if name == "slide":
        drift = np.linalg.norm(trial[:, :2] - ref[:, :2], axis=1)
        check("xy_max_m", drift.max(), hi=0.025)
        v1, v2 = [np.linalg.norm(t[99, 3:5]) for t in (trial, ref)]
        check("speed_error_at_200ms_m_s", abs(v1 - v2), hi=0.08)
    if name == "motor":
        check("angle_final_max_rad", np.abs(trial[-1, 6:9] - ref[-1, 6:9]).max(), hi=0.015)
    for prefix, t in (("test", trial), ("mujoco", ref)):
        if name == "swing":
            check(prefix + "_crossings", np.count_nonzero(np.diff(np.signbit(t[:, 6]))), 2)
        if name == "slide":
            check(prefix + "_distance_m", np.linalg.norm(t[-1, :2]), 0.30)
            check(prefix + "_end_speed_m_s", np.linalg.norm(t[-1, 3:5]), hi=0.02)
        if name == "motor":
            check(prefix + "_closest_x_rad", np.abs(t[:, 6] - 0.35).min(), hi=0.01)
            check(prefix + "_overshoot_rad", max(t[:, 6].max() - 0.35, 0), hi=0.015)
            check(prefix + "_y_motion_rad", np.abs(t[:, 7]).max(), 0.08)
            check(prefix + "_z_motion_rad", np.abs(t[:, 8]).max(), 0.08)
    return checks


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--case", choices=CASES, help="debug a single case, never grants a stage pass")
    case = cli.parse_args().case
    cases = [case] if case else CASES
    ref = {name: reference(name) for name in cases}
    report = dict(mujoco=mj.mj_versionString(), numpy=np.__version__, dt=DT, steps=CASES)
    passed = True
    if not case:
        report["tree"] = check_tree()
        passed = report["tree"]["passed"]
    for backend in ("cpu", "metal"):
        test = run(backend, case)
        report[backend] = {}
        for name in cases:
            checks = compare(name, test[name], ref[name])
            ok = all(check["passed"] for check in checks.values())
            passed &= ok
            report[backend][name] = checks
            print(backend, name, "PASS" if ok else "FAIL",
                  " ".join(f"{k}={c['value']:.8g}" for k, c in checks.items()))
    report["passed"] = passed
    Path(f"build/{case or 'physics'}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(case or "STAGE 1", "PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
