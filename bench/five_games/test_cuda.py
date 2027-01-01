"""Exercise stock training commands and synthetic logs without CUDA or training."""
import configparser
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cuda


DEFAULT = """[base]
env_name = None
seed = 73
run_id = 'None'
checkpoint_dir = checkpoints
log_dir = logs
checkpoint_interval = 500
eval_episodes = 10000
[vec]
total_agents = 8
[policy]
hidden_size = 128
num_layers = 4
[train]
gpus = 1
horizon = 16
learning_rate = 0.015
total_timesteps = 10_000_000
[selfplay]
enabled = 0
[sweep]
downsample = 2
"""

GAME = """[base]
env_name = asteroids
checkpoint_interval = 200
[env]
size = 500
[policy]
hidden_size = 256
[vec]
total_agents = 4
[train]
horizon = 8
total_timesteps = 1_000
learning_rate = 0.005
"""


class Cuda(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name).resolve() / "pufferlib"
        self.folder = self.source.parent / "run with spaces"
        self.args = self.source, "asteroids", 17, self.folder, 1000
        self.default = self.source / "config/default.ini"
        self.game = self.source / "config/asteroids.ini"
        self.default.parent.mkdir(parents=True)
        self.default.write_text(DEFAULT)
        self.game.write_text(GAME)

    @patch("cuda.subprocess.run")
    @patch.dict(os.environ, MODE="cpu", PRECISION="-DPRECISION_FLOAT", OUTPUT_NAME="other",
                NVCC_EXTRA="-DPRECISION_FLOAT")
    def test_build_selects_the_default_trainer_with_a_cpu_game(self, build):
        game = self.source / "ocean/asteroids/asteroids.h"
        game.parent.mkdir(parents=True)
        game.touch()
        log = self.folder / "build.log"
        with self.assertRaises(OSError):
            cuda.build(self.source, "asteroids", log)
        binary = self.source / "puffer"
        binary.touch(mode=0o755)
        cuda.build(self.source, "asteroids", log)
        args, kwargs = build.call_args
        self.assertEqual(args[0], ["bash", "build.sh", "asteroids"])
        self.assertEqual(kwargs["cwd"], self.source)
        self.assertTrue(kwargs["check"])
        self.assertFalse({"PRECISION", "OUTPUT_NAME", "MODE", "NVCC_EXTRA"} & kwargs["env"].keys())

    def test_shared_recipe_restores_defaults_and_tuned_keeps_game_settings(self):
        for tuned in (False, True):
            cmd = cuda.command(*self.args, tuned)
            self.assertEqual(cmd[:3], [str(self.source / "puffer"), "train", "--headless"])
            self.assertIn("--train.total_timesteps=1000", cmd)
            self.assertIn("--base.seed=17", cmd)
            self.assertIn("--base.eval_episodes=0", cmd)
            self.assertIn("--base.checkpoint_interval=0", cmd)
            self.assertIn(f"--base.log_dir={self.folder / 'logs'}", cmd)
            self.assertFalse(any(arg.startswith("--env.") for arg in cmd))
            for arg in ("--vec.total_agents=8", "--policy.hidden_size=128",
                        "--train.horizon=16", "--train.learning_rate=0.015"):
                self.assertEqual(arg in cmd, not tuned)

    def test_undeclared_override_wrong_budget_or_out_of_range_seed(self):
        with self.assertRaises(ValueError):
            cuda.command(*self.args[:-1], 896, False)
        with self.assertRaises(ValueError):
            cuda.command(self.source, "asteroids", 2**31, self.folder, 1000, False)
        self.default.write_text(DEFAULT.replace("eval_episodes = 10000", ""))
        with self.assertRaisesRegex(ValueError, "base.eval_episodes"):
            cuda.command(*self.args, False)

    def artifacts(self, tuned=False):
        # Imitate the upstream INI overlay and its final (unaveraged) metrics bin.
        ini = configparser.ConfigParser()
        ini.read([self.default, self.game])
        for arg in cuda.command(*self.args, tuned)[3:]:
            name, value = arg[2:].split("=", 1)
            section, key = name.split(".")
            ini[section][key] = value
        run_id = ini["base"]["run_id"]
        total = 992 if tuned else 896
        ini["metrics"] = {"agent_steps": f"512,{total}", "uptime": "0.2,0.4"}
        log = self.folder / "logs/asteroids" / f"{run_id}.ini"
        log.parent.mkdir(parents=True)
        with log.open("w") as out:
            ini.write(out)
        checkpoint = self.folder / "checkpoints/asteroids" / run_id / f"{total:016d}.bin"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(bytes(16))
        return log, checkpoint

    def test_default_checkpoint_counts_full_rollouts(self):
        _, checkpoint = self.artifacts()
        self.assertEqual(cuda.validate(*self.args, False), checkpoint)

    def test_tuned_checkpoint_counts_its_own_rollouts(self):
        _, checkpoint = self.artifacts(tuned=True)
        self.assertEqual(cuda.validate(*self.args, True), checkpoint)

    def test_mismatched_settings_or_incomplete_history_fail(self):
        log, _ = self.artifacts()
        original = log.read_text()
        for old, new in (("seed = 17", "seed = 18"), ("size = 500", "size = 600"),
                         ("hidden_size = 128", "hidden_size = 256"), ("512,896", "512,1000"),
                         ("512,896", "896"), ("0.2,0.4", "0.2,nan")):
            with self.subTest(value=new), self.assertRaises(ValueError):
                log.write_text(original.replace(old, new))
                cuda.validate(*self.args, False)

    def test_missing_empty_or_extra_checkpoint_fails(self):
        _, checkpoint = self.artifacts()
        checkpoint.unlink()
        with self.assertRaises(ValueError):
            cuda.validate(*self.args, False)
        checkpoint.touch()
        with self.assertRaises(ValueError):
            cuda.validate(*self.args, False)
        checkpoint.write_bytes(bytes(16))
        checkpoint.with_name("other.bin").write_bytes(bytes(16))
        with self.assertRaises(ValueError):
            cuda.validate(*self.args, False)

    @unittest.skipUnless(os.environ.get("PUFFERLIB"), "set PUFFERLIB to check pinned game settings")
    def test_all_pinned_games_accept_both_recipes(self):
        checkout = Path(os.environ["PUFFERLIB"]).resolve()
        # Exercise upstream's actual option parser without building CUDA or running a game.
        parser = self.source / "parse"
        code = """
            #include "ini.h"
            int main(int argc, char **argv) {
                Ini ini = {0};
                puf_ini_load_env(&ini, argv[1], argc - 2, argv + 2);
                puf_ini_write(stdout, &ini);
                puf_ini_free(&ini);
                return 0;
            }
        """
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-I", checkout / "src",
                        "-x", "c", "-", "-o", parser], input=code, text=True, check=True)
        games = json.loads(Path(__file__).with_name("recipe.json").read_text())["games"]
        for game, spec in games.items():
            for tuned in (False, True):
                with self.subTest(game=game, tuned=tuned):
                    folder = self.folder / game / str(tuned)
                    args = checkout, game, 17, folder, spec["steps"], tuned
                    cmd = cuda.command(*args)
                    self.assertIn(f"--train.total_timesteps={spec['steps']}", cmd)
                    text = subprocess.check_output([parser, game, *cmd[3:]], cwd=checkout, text=True)
                    resolved = configparser.ConfigParser()
                    resolved.read_string(text)
                    if not tuned:
                        self.assertEqual(resolved.getint("vec", "total_agents"), 4096)
                        self.assertEqual(resolved.getint("train", "horizon"), 64)
                        self.assertEqual(resolved.getint("policy", "hidden_size"), 128)
                        self.assertEqual(resolved.getint("policy", "num_layers"), 4)
                    batch = resolved.getint("vec", "total_agents") * resolved.getint("train", "horizon")
                    total = spec["steps"] // batch * batch
                    points = resolved.getint("sweep", "downsample")
                    run_id = resolved["base"]["run_id"]
                    log = folder / "logs" / game / f"{run_id}.ini"
                    log.parent.mkdir(parents=True)
                    log.write_text(text + "\n[metrics]\nagent_steps = " + ",".join([str(total)] * points)
                                   + "\nuptime = " + ",".join(["1"] * points) + "\n")
                    final = folder / "checkpoints" / game / run_id / f"{total:016d}.bin"
                    final.parent.mkdir(parents=True)
                    final.write_bytes(bytes(16))
                    self.assertEqual(cuda.validate(*args), final)


if __name__ == "__main__":
    unittest.main()
