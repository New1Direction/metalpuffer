"""Compare the Metal version of GNM Head with Google's own NumPy code, point by point.

    make check GNM=path/to/google/GNM

Needs that checkout's Python requirements. Six faces: the average one, then five
with random identities, expressions, joint rotations and positions.
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

if len(sys.argv) != 2:
    sys.exit(__doc__)
sys.path.insert(0, sys.argv[1])
from gnm.shape import gnm_numpy  # noqa: E402

LIMIT = 2e-6  # metres
FACES = 6

here = pathlib.Path(__file__).resolve().parent
model = gnm_numpy.GNM.from_custom_file(str(here / "data/gnm_head.npz"))
rng = np.random.default_rng(5)
identity = rng.normal(size=(FACES, model.identity_dim)).astype("f4")
expression = rng.normal(size=(FACES, model.expression_dim)).astype("f4") * 0.7
rotation = (rng.normal(size=(FACES, model.num_joints, 3)) * 0.35).astype("f4")
position = (rng.normal(size=(FACES, 3)) * 0.1).astype("f4")
for x in (identity, expression, rotation, position):
    x[0] = 0
want = np.asarray(model(identity=identity, expression=expression, rotations=rotation, translation=position))

with tempfile.TemporaryDirectory() as folder:
    given, got = pathlib.Path(folder, "in.bin"), pathlib.Path(folder, "out.bin")
    np.concatenate([x.ravel() for x in (identity, expression, rotation, position)]).astype("f4").tofile(given)
    subprocess.run([here / "build/people", "--dir", here, "--data", here / "data", "--check", given, "--out", got], check=True)
    ours = np.fromfile(got, "f4").reshape(want.shape)

gap = np.linalg.norm(ours - want, axis=2).max(axis=1)
moved = np.linalg.norm(want[1:] - want[0], axis=2).max()
print(f"{want.shape[1]:,} points on each of {FACES} faces; the faces differ by up to {moved * 100:.0f} cm")
print("largest gap on each face, in micrometres:", " ".join(f"{g * 1e6:.2f}" for g in gap))
if not (np.isfinite(gap).all() and gap.max() < LIMIT):
    sys.exit("FAIL: further from Google's code than 2 micrometres")
print("PASS")
