"""Historical checkpoints serve only as held-out tests of the two file readers."""
import gzip
import json
import subprocess
import tempfile
from pathlib import Path

from common import RAW, ROOT, XP, dump, require, sha
from evaluate import score


def run(out):
    src = RAW / "fixtures"
    with tempfile.TemporaryDirectory() as tmp:
        mpw = Path(tmp)/"s601.mpw"
        mpw.write_bytes(gzip.decompress((src / "old_metal_s601.mpw.gz").read_bytes()))
        results = {}
        for engine, checkpoint, layers in [("mpw", mpw, 2), ("puffer", src / "old_cuda_s101.bin", 4)]:
            spec = f"{engine}:{checkpoint}"
            logits = json.loads(subprocess.check_output(
                [XP / "build/eval_logits", spec, "128", "--puffer-layers", str(layers)], cwd=ROOT))
            require(not logits["mismatches"], "batch dependent logits")
            result = score(spec, 210101, 32, layers=layers, output=out/f"{engine}.csv.gz", crosscheck=True)
            result.update(checkpoint_sha256=sha(checkpoint), logits_check=logits)
            results[engine] = result
            print(engine, result["score"], "all 32 trajectories identical to original evaluator")
        results["uniform"] = score("uniform", 210101, 1024, output=out/"uniform.csv.gz", crosscheck=True)
        print("uniform 1024 identical")
        dump(out/"validation.json", results)


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
