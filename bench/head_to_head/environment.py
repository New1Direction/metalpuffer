"""Source pin, config, numerical build and environment compatibility record."""
from __future__ import annotations
import configparser
import re

from common import BUILD, MANIFESTS, STOCK, XP, dump, load, read, require, sha, source_check
from overlay import PLUGIN

UP = XP / "reference/pufferlib"
CU = UP / "ocean/breakout/breakout.cu"


def manifest():
    cfg = configparser.ConfigParser()
    cfg.read([UP / "config/default.ini", UP / "config/breakout.ini"])
    env = {k: int(v) for k, v in cfg["env"].items()}
    numeric = dict(re.findall(r"^#define PB_(\w+) ([0-9.]+)f?$", load(STOCK), re.M))
    for key, value in env.items():
        if key not in ("num_agents", "continuous", "dr", "num_bots"):
            require(float(numeric[key.upper()]) == value, "configuration mismatch: " + key)
    require(env["num_agents"] == 1 and not env["continuous"], "wrong action space")
    for token in ("#define OBS_SIZE 118", "#define BREAKOUT_THREADS_PER_ENV 8",
                  "#define ACT_SIZES {3}", "env->num_balls < 0", "env->score == c->max_score"):
        require(token in load(CU), token)
    require(float(numeric["OBS_SIZE"]) == 118, "observation dimension changed")
    return {
        "authority": "ocean/breakout/breakout.cu", "source": read(MANIFESTS / "sources.json")["pufferlib"]["head"],
        "sha256": {"breakout.cu": sha(CU), "breakout.ini": sha(UP / "config/breakout.ini"),
                   "default.ini": sha(UP / "config/default.ini"), "stock_metal": sha(STOCK),
                   "reference_metal": sha(PLUGIN), "corrections": sha(BUILD / "libm.bin"),
                   "evaluator": sha(XP / "eval/breakout_eval.c"), "reference": sha(XP / "reference/breakout_ref.c")},
        "ini": env, "observation_dim": 118,
        "observations": ["paddle_x / 576", "paddle_y / 330", "ball_x / 576", "ball_y / 330",
                         "ball_vx / 512", "ball_vy / 512", "balls_fired / 5", "score / 864", "0", "0",
                         "row-major destroyed[0..107]"],
        "precision": {"state": "binary32", "obs": "bf16 RNE", "metal_destinations": ["fp16", "fp32"],
                      "reference": "C11 -O2 -ffp-contract=fast host libm", "metal": "safe, precise"},
        "actions": ["NOOP", "LEFT", "RIGHT"], "launch_ignores_movement": True,
        "paddle_x_range": [0, "576-paddle_width"], "paddle_y": 312,
        "initial": {"paddle_x": 257, "ball": [272, 135], "velocity": [0, 0], "lives_counter": 5,
                    "score": 0, "tick": 0, "hits": 0, "destroyed": 0, "balls_fired": 0},
        "rng": {"algorithm": "xorshift32", "shifts": [13, 17, 5], "fallback": "0xa341316c",
                "training_seed": "lane + 1", "reset_reseeds": False, "launch_angle": "pi / 3.25"},
        "simulation_hz": 60, "bricks": {"top": 50, "row_points": [7, 7, 4, 4, 1, 1],
                    "board_points": 432, "reset": "paddle contact with score == 432"},
        "collisions": {"order": ["bricks by row then column", "walls", "paddle"],
                       "time": "(0,1]", "rule": "positive overlap, earliest time, greatest overlap, first tie"},
        "difficulty": {"increment": 64, "hits_per_increment": 4, "rows_force_max": [0,1,2],
                       "ceiling_paddle_width": 31, "curriculum": False},
        "reward": "brick points summed over three frames", "raw_score": "Log.score delta at terminal",
        "normalized_perf": "score / 864", "lose_ball": "ball_y >= 320",
        "termination": "num_balls < 0 or score == 864", "auto_reset": "continue remaining frames",
        "training_truncation": None, "evaluation_cap_decisions": 36000, "truncated_score": "current score",
        "unit": "one single-agent transition = one decision = three internal frames"
    }


if __name__ == "__main__":
    source_check("metal")
    dump(MANIFESTS / "environment.json", manifest())
