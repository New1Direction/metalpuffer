"""Check a non-planar, non-stationary articulated free body against MuJoCo."""

import subprocess
import mujoco as mj
import numpy as np


def check_tree():
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <default>
        <joint armature="0.01"/>
        <geom type="capsule" contype="0" conaffinity="0"/>
      </default>
      <worldbody>
        <body pos="0 0 3">
          <freejoint/>
          <geom mass="5" size="0.1" fromto="0 0 0 0 0 0.3"/>
          <body pos="0 0.1 0">
            <joint axis="1 0 0"/><joint axis="0 1 0"/><joint axis="0 0 1"/>
            <geom mass="2" size="0.05" fromto="0 0 0 0 0 -0.4"/>
            <body pos="0 0 -0.4">
              <joint axis="0 1 0"/>
              <geom mass="1.2" size="0.04" fromto="0 0 0 0 0 -0.32"/>
            </body>
          </body>
          <body pos="0 -0.1 0">
            <joint axis="1 0 0"/>
            <geom mass="1.5" size="0.06" fromto="0 0 0 0.4 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    data = mj.MjData(model)
    data.qpos[7:] = (0.3, -0.5, 0.2, 0.4, -0.3)
    data.qvel[:] = (0.2, -0.3, 0.6, 0.8, 0.5, -0.2, 0.6, -0.4, 0.7, -0.4, 0.1)
    data.qfrc_applied[6:] = (2, -1.5, 0.25, 1.2, -0.45)
    mj.mj_forward(model, data)
    result = subprocess.check_output(["./build/tree"], text=True)
    values = np.fromstring(result, sep="\n")
    if values.shape != (model.nv,):
        raise ValueError("missing acceleration")
    error = np.max(np.abs(data.qacc - values))
    passed = bool(error <= 0.0005)
    print("cpu tree", "PASS" if passed else "FAIL", f"acceleration_max={error:.8g}")
    return dict(cpu=values.tolist(), mujoco=data.qacc.tolist(), error=float(error),
                maximum=0.0005, passed=passed)


if __name__ == "__main__":
    raise SystemExit(0 if check_tree()["passed"] else 1)
