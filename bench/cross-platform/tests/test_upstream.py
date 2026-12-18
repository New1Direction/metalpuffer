"""Tests for runner/upstream.py: the pin, checking a checkout against the vendored files, fetching, building and
checking a run's resolved configuration. A local git repository stands in for GitHub, so nothing is downloaded.

Run from the repository root: python3 bench/cross-platform/tests/test_upstream.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import upstream  # noqa: E402

VENDORED = upstream.XP / "reference" / "pufferlib"
PINNED = "64e45702080a4fd60873ba0fbd0de6f08a16520b"
RUN_LOG = """# PufferLib log v1

[base]
env_name = breakout
seed = 101
headless = true

[train]
learning_rate = 0.062700000000000006
horizon = 32
replay_ratio = 1

[vec]
total_agents = 4096

[metrics]
agent_steps = 0,131072
"""


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


class ManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_the_pin_is_the_manifest_header(self) -> None:
        self.assertEqual(upstream.pin(), {"repository": "https://github.com/PufferAI/PufferLib", "branch": "5.0",
                                          "commit": PINNED})

    def test_a_manifest_without_a_commit_is_refused(self) -> None:
        bad = self.dir / "MANIFEST.sha256"
        bad.write_text("# repository: https://example.invalid/x\n# branch: 5.0\n")
        with self.assertRaisesRegex(ValueError, "commit"):
            upstream.pin(bad)

    def test_the_vendored_copy_matches_its_own_manifest(self) -> None:
        self.assertEqual(upstream.verify_checkout(VENDORED), [])

    def test_a_changed_or_missing_file_is_named(self) -> None:
        checkout = self.dir / "checkout"
        shutil.copytree(VENDORED, checkout)
        (checkout / "config" / "breakout.ini").write_text("[train]\nhorizon = 64\n")
        (checkout / "src" / "puffercpu.c").unlink()
        self.assertEqual(sorted(upstream.verify_checkout(checkout)), ["config/breakout.ini", "src/puffercpu.c"])


class FetchTest(unittest.TestCase):
    """A local repository holding the vendored files on branch 5.0 plays the part of GitHub."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.origin = self.dir / "origin"
        shutil.copytree(VENDORED, self.origin)
        git(self.origin, "init", "-q", "-b", "5.0")
        git(self.origin, "add", "-A")
        git(self.origin, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "pinned")
        self.commit = git(self.origin, "rev-parse", "HEAD")
        (self.origin / "README").write_text("a later commit on the branch\n")
        git(self.origin, "add", "-A")
        git(self.origin, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "later")
        self.manifest = self.dir / "MANIFEST.sha256"
        body = "".join(line + "\n" for line in upstream.MANIFEST.read_text().splitlines() if not line.startswith("#"))
        self.manifest.write_text(f"# repository: {self.origin}\n# branch: 5.0\n# commit: {self.commit}\n{body}")
        self.checkout = self.dir / "checkout"
        self.log = self.dir / "fetch.log"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_the_pinned_commit_is_checked_out_and_verified_even_when_the_branch_moved_on(self) -> None:
        got = upstream.fetch(self.checkout, self.log, self.manifest)
        self.assertEqual(got["head"], self.commit)
        self.assertNotEqual(got["branch_head_now"], self.commit)
        self.assertEqual(git(self.checkout, "rev-parse", "HEAD"), self.commit)
        self.assertGreater(got["files_verified"], 10)

    def test_fetching_again_reuses_the_clone(self) -> None:
        upstream.fetch(self.checkout, self.log, self.manifest)
        self.assertEqual(upstream.fetch(self.checkout, self.log, self.manifest)["head"], self.commit)

    def test_a_locally_modified_checkout_is_refused(self) -> None:
        upstream.fetch(self.checkout, self.log, self.manifest)
        (self.checkout / "config" / "default.ini").write_text("[train]\n")
        with self.assertRaisesRegex(SystemExit, "local changes"):
            upstream.fetch(self.checkout, self.log, self.manifest)

    def test_a_commit_whose_files_differ_from_the_vendored_copy_is_refused(self) -> None:
        (self.origin / "ocean" / "breakout" / "breakout.cu").write_text("// not the vendored file\n")
        git(self.origin, "add", "-A")
        git(self.origin, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "changed")
        changed = git(self.origin, "rev-parse", "HEAD")
        self.manifest.write_text(self.manifest.read_text().replace(self.commit, changed))
        with self.assertRaisesRegex(SystemExit, "breakout.cu"):
            upstream.fetch(self.checkout, self.log, self.manifest)


class BuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.log = self.dir / "build.log"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_the_build_runs_build_sh_with_the_given_environment_and_hashes_the_binary(self) -> None:
        (self.dir / "build.sh").write_text('echo "args=$* arch=$NVCC_ARCH" > puffer\n')
        got = upstream.build(self.dir, self.log, {"NVCC_ARCH": "sm_120"})
        self.assertEqual((self.dir / "puffer").read_text(), "args=breakout --cu arch=sm_120\n")
        self.assertEqual(len(got["sha256"]), 64)
        self.assertEqual(got["env"], {"NVCC_ARCH": "sm_120"})

    def test_a_failed_build_stops_with_its_log(self) -> None:
        (self.dir / "build.sh").write_text("echo 'nvcc: not found' >&2; exit 127\n")
        with self.assertRaisesRegex(SystemExit, "exit 127"):
            upstream.build(self.dir, self.log, {})
        self.assertIn("nvcc: not found", self.log.read_text())


    def test_a_failed_build_is_caught_even_with_an_old_binary_left_behind(self) -> None:
        (self.dir / "puffer").write_text("from an earlier build\n")
        (self.dir / "build.sh").write_text("exit 2\n")
        with self.assertRaisesRegex(SystemExit, "exit 2"):
            upstream.build(self.dir, self.log, {})


class ResolvedConfigTest(unittest.TestCase):
    def test_the_resolved_configuration_stops_at_the_metrics(self) -> None:
        resolved = upstream.parse_run_log(RUN_LOG)
        self.assertEqual(sorted(resolved), ["base", "train", "vec"])
        self.assertEqual(resolved["train"]["horizon"], "32")

    def test_overrides_that_ran_as_asked_raise_nothing(self) -> None:
        cmd = ["./puffer", "train", "--headless", "--train.learning_rate=0.0627", "--train.horizon=32",
               "--train.replay-ratio=1", "--vec.total_agents=4096", "--base.seed=101"]
        self.assertEqual(upstream.resolved_mismatches(cmd, RUN_LOG), [])

    def test_a_value_that_ran_differently_is_named(self) -> None:
        got = upstream.resolved_mismatches(["--train.horizon=64"], RUN_LOG)
        self.assertEqual(got, ["train.horizon: asked 64, ran 32"])

    def test_an_override_missing_from_the_log_is_named(self) -> None:
        got = upstream.resolved_mismatches(["--train.horizn=32"], RUN_LOG)
        self.assertEqual(got, ["train.horizn: not in the run log"])

    def test_text_values_are_compared_as_text(self) -> None:
        self.assertEqual(upstream.resolved_mismatches(["--base.env_name=breakout"], RUN_LOG), [])
        self.assertEqual(upstream.resolved_mismatches(["--base.env_name=pong"], RUN_LOG),
                         ["base.env_name: asked pong, ran breakout"])


if __name__ == "__main__":
    unittest.main()
