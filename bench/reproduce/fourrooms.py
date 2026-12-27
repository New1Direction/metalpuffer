"""Share the exact FourRooms command between training and saved-policy replay."""
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "learners"))
import quality

TASK = 4
GAMES = quality.GAMES


def recipe(name, seed, count):
    """Return the trainer flags and the evaluation points for this budget."""
    if name == "fourrooms":
        return quality.flags(json.loads(quality.FILE.read_text()), TASK, seed, count), quality.MARKS
    if name == "fourrooms-400k":
        folder = str(BENCH / "fewer_decisions")
        if folder not in sys.path:
            sys.path.insert(0, folder)
        import repaired
        flags = repaired.arguments(seed, count)
        return flags, ["--eval-at", flags[flags.index("--steps-per-learner") + 1]]
    raise ValueError(f"Unknown FourRooms recipe: {name}")
