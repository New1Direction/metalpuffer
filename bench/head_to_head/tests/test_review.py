"""A failed or changed replay must close the gate before a benchmark stage."""

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cuda_build
from canonical import enforce
from common import RAW, read, dump
from cuda_control import diagnose
from machine import environment_gate
import package_evidence
from protocol_runner import execute


class Guardrails(unittest.TestCase):
    def test_source_only_clean_checkout(self):
        # Simulate the first operation of prepare.cuda without the external checkout.
        with tempfile.TemporaryDirectory() as root:
            target = pathlib.Path(root) / "fresh" / "build"

            def prepare(_):
                (target / "cuda").mkdir()
                raise RuntimeError("stage was reached")

            with (
                patch.object(cuda_build, "BUILD", target),
                patch.object(cuda_build, "source_check"),
                patch.object(cuda_build, "cuda", side_effect=prepare),
            ):
                with self.assertRaisesRegex(RuntimeError, "stage was reached"):
                    cuda_build.build(pathlib.Path(root), source_only=True)

    def test_replaced_canonical_verdict(self):
        with tempfile.TemporaryDirectory() as root:
            location = pathlib.Path(root)
            for name in ("numeric1", "fp32", "inline"):
                source = RAW / "metal" / (name + ".json")
                (location / source.name).write_bytes(source.read_bytes())
            dump(location / "canonical.json", {"pass": True})
            with self.assertRaisesRegex(ValueError, "changed canonical"):
                enforce("metal", location)

    def test_host_arithmetic_change_blocks_direct_session(self):
        with tempfile.TemporaryDirectory() as root:
            location = pathlib.Path(root)
            for name in ("numeric1", "fp32", "inline"):
                source = RAW / "metal" / (name + ".json")
                data = read(source)
                data["runs"]["free"]["ref_float"] = "0" * 32
                dump(location / source.name, data)
            dump(location / "canonical.json", read(RAW / "metal/canonical.json"))
            with self.assertRaisesRegex(ValueError, "canonical replay failed"):
                environment_gate("metal", location)

    def test_diagnostic_cannot_substitute_for_a_gate(self):
        with tempfile.TemporaryDirectory() as root:
            location = pathlib.Path(root)
            for changes in (
                {"eligible": True},
                {"complete": True},
                {"backend": "metal"},
                {"stage": "preflight"},
            ):
                outcome = dict(
                    stage="parity", backend="cuda", complete=False, eligible=False
                )
                outcome.update(changes)
                dump(location / "outcome.json", outcome)
                with self.assertRaisesRegex(ValueError, "requires a failed native"):
                    diagnose(location)
                self.assertFalse((location / "host-control.json").exists())

    def test_failed_preflight_preserved_and_checked(self):
        with (
            tempfile.TemporaryDirectory() as root,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            folder = pathlib.Path(root) / "unavailable"
            with (
                patch("protocol_runner.preflight", side_effect=ValueError("no device")),
                patch("protocol_runner.prepare_environment") as checkout,
                patch("protocol_runner.Block.run") as run,
            ):
                with self.assertRaisesRegex(ValueError, "no device"):
                    execute("cuda", folder)
                checkout.assert_not_called()
                run.assert_not_called()
            package_evidence.verify(folder)
            self.assertTrue(folder.with_suffix(".tar.gz.sha256").is_file())
            self.assertFalse(read(folder / "outcome.json")["eligible"])
            with self.assertRaises(FileExistsError):
                execute("cuda", folder)
            (folder / "outcome.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed evidence"):
                package_evidence.verify(folder)
