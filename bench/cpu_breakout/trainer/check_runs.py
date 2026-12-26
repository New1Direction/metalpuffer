#!/usr/bin/env python3
"""Check whole runs of the CPU trainer: python3 check_runs.py TRAINER GAME_CONFIG EMPTY_OR_NEW_WORK_FOLDER

A seed gives the same files from any number of processes, the files have the right shape and agree with each other, the
110 unread observations have zero weight, and every command that differs from the built-in recipe is refused.
"""

import json
import math
import tempfile
import struct
import subprocess
import sys
from pathlib import Path

HIDDEN, SEEN, READ, PADDED = 24, 118, 8, 120
GAINS = "1x0.25,1x1,1x96,1x4,1x192,1x96,1x1,1x1,1x0.003,1x0.003,108x0.003"
SCALES = "1x0.25,1x1,1x1,1x0.25,1x1,1x1,1x0.25,1x0.25,1x0.001,1x0.001,108x0.001"
SETTINGS = (
    "--arch mlp --num-envs 512 --bptt 32 --layers 1 --hidden 24 --epochs 1 --minibatches 4 --no-tui --clamp-rewards "
    "--gae-recompute --no-adv-norm --opt muon --lr-schedule cosine --muon-momentum 0.869982362 --muon-lr 0.0627130643 "
    "--lr 0.1 --fp32 --gamma 0.99 --gae-lambda 0.982877254 --clip-coef 0.81228894 --vf-coef 0.5 --ent-coef 0.00489364704 "
    f"--max-grad-norm 1.10759413 --vf-clip-coef 4.97819614 --muon-input-gains {GAINS} --muon-input-l1 0.007 "
    f"--muon-input-pair 0,2 --muon-input-init {SCALES} --inputs {READ}"
).split()
ROLLOUTS = 20


def command(trainer, game, folder, seed=7, workers=9, settings=SETTINGS, rollouts=ROLLOUTS):
    files = ["--log", folder / "train.jsonl", "--save", folder / "ck", "--export-infer", folder / "net.mpw"]
    run = ["--seed", seed, "--total-steps", 16384 * rollouts, "--workers", workers, "--game", game]
    return [str(x) for x in [trainer, *run, *files, *settings]]


def train(trainer, game, folder, **options):
    folder.mkdir()
    done = subprocess.run(command(trainer, game, folder, **options), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "NaNs=NO" in done.stdout, done.stderr
    return (folder / "ck").read_bytes(), (folder / "net.mpw").read_bytes()


def network(raw):
    """Weight blocks of the exported network, in file order."""
    values, at, blocks = struct.unpack_from(f"<{len(raw) // 4 - 32}f", raw, 128), 0, []
    for size in (HIDDEN * SEEN, HIDDEN, HIDDEN * HIDDEN, HIDDEN, 3 * HIDDEN, 3, HIDDEN, 1):
        blocks.append(values[at : at + size])
        at += size
    assert at == len(values) and all(map(math.isfinite, values)), "the exported network has the wrong size"
    return blocks


def checkpoint(raw):
    """The same blocks from the checkpoint. Each starts on a 64-float border, and an unused one follows the sixth."""
    values, at, blocks = struct.unpack_from(f"<{(len(raw) - 136) // 4}f", raw, 136), 0, []
    for size in (HIDDEN * PADDED, HIDDEN, HIDDEN * HIDDEN, HIDDEN, 3 * HIDDEN, 3, 3, HIDDEN, 1):
        blocks.append(values[at : at + size])
        at += -(-size // 64) * 64
    assert at == len(values) and len(raw) == 16008, "the checkpoint has the wrong size"
    rows = [blocks[0][r * PADDED : (r + 1) * PADDED] for r in range(HIDDEN)]
    assert not any(v for row in rows for v in row[SEEN:]) and not any(blocks.pop(6)), "padding is not zero"
    return [tuple(v for row in rows for v in row[:SEEN]), *blocks[1:]]


def check_log(folder):
    rows = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    assert len(rows) == ROLLOUTS and [r["steps"] for r in rows] == [16384 * i for i in range(1, ROLLOUTS + 1)]
    assert all(math.isfinite(v) for r in rows for v in r.values())
    assert all(a["elapsed_s"] <= b["elapsed_s"] for a, b in zip(rows, rows[1:]))
    assert abs(rows[0]["entropy"] - math.log(3)) < 0.01, "a fresh policy should be close to random"
    assert rows[0]["lr"] == 0.1 and rows[-1]["ep_return"] > 0 and 0 < rows[-1]["entropy"] < rows[0]["entropy"]


def refused(trainer, game, folder, settings, **options):
    done = subprocess.run(command(trainer, game, folder, settings=settings, **options), capture_output=True, text=True, timeout=60)
    return done.returncode == 2 and "breakout_cpu:" in done.stderr and not any(folder.iterdir())


def different(value):
    """Another value of the same kind: numbers move by 1%, words and lists change their last character."""
    try:
        return str(float(value) * 1.01)
    except ValueError:
        return value + "1"


def check_refusals(trainer, game, folder):
    folder.mkdir()
    for flag in [s for s in SETTINGS if s.startswith("--")]:
        at = SETTINGS.index(flag)
        has_value = at + 1 < len(SETTINGS) and not SETTINGS[at + 1].startswith("--")
        without = SETTINGS[:at] + SETTINGS[at + 1 + has_value :]
        assert refused(trainer, game, folder, without), f"accepted a command without {flag}"
        if has_value:
            changed = [*SETTINGS[: at + 1], different(SETTINGS[at + 1]), *SETTINGS[at + 2 :]]
            assert refused(trainer, game, folder, changed), f"accepted a changed {flag}"
    for count in ("1junk", "1.2", "", "2147483647", "4294967297"):
        invalid = GAINS.replace("1x1,", count + "x1,", 1)
        args = [invalid if value == GAINS else value for value in SETTINGS]
        assert refused(trainer, game, folder, args), f"accepted a bad repetition count {count!r}"
    for extra in (["--fp16"], ["--load", "x"], ["--gamma", "0.99"], ["--m4-maxout"], ["stray"]):
        assert refused(trainer, game, folder, [*SETTINGS, *extra]), f"accepted {extra}"
    for options in (dict(workers=0), dict(workers=11), dict(seed="-1"), dict(seed="7x"), dict(rollouts=0), dict(rollouts=0.5)):
        assert refused(trainer, game, folder, SETTINGS, **options), f"accepted {options}"


def main(trainer, game, work):
    root = Path(work).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix="check-") as tmp:
        check(Path(trainer).resolve(), Path(game).resolve(), Path(tmp))


def check(trainer, game, work):
    runs = {n: train(trainer, game, work / f"workers-{n}", workers=n) for n in (1, 4, 9, 10)}
    assert len(set(runs.values())) == 1, "the number of processes changes the result"
    print("pass  same checkpoint and network from 1, 4, 9 and 10 processes")
    assert train(trainer, game, work / "other-seed", seed=8) != runs[9], "the seed changes nothing"
    ck, mpw = runs[9]
    header = [0x3157504D, 5, SEEN, HIDDEN, 1, 0, 1, 3, *[0] * 7, 3, *[0] * 7, 1, 1, 1, *[0] * 6]
    assert list(struct.unpack_from("<32I", mpw)) == header, "the exported network's header changed"
    assert checkpoint(ck) == network(mpw), "checkpoint and network differ"
    print("pass  checkpoint and exported network hold the same weights")
    encoder = network(mpw)[0]
    unread = [encoder[r * SEEN + i] for r in range(HIDDEN) for i in range(READ, SEEN)]
    read = [max(abs(encoder[r * SEEN + i]) for r in range(HIDDEN)) for i in range(READ)]
    assert not any(unread) and all(read), "the network should read exactly the first 8 observations"
    print("pass  zero weight on the 110 observations the network does not read")
    check_log(work / "workers-9")
    print("pass  training log")
    check_refusals(trainer, game, work / "refused")
    print("pass  every missing, changed, repeated or unknown setting is refused")


if __name__ == "__main__":
    main(*sys.argv[1:])
