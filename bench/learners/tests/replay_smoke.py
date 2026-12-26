"""Protect the pre-refresh engine's 336 archived observations, including poor runs."""
from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from campaign import emit, metadata, output, run, TASKS
from quality import FILE, trials


def records(rows):
    return [{k:v for k,v in x.items() if k not in ("train_s","evaluation_s")}
            for x in rows if x["type"] in ("policy","initial")]


def check(f):
    matches = 0
    emit(f,metadata())
    expected = json.loads(Path(__file__).with_name("smoke_sha256.json").read_text())
    config = json.loads(FILE.read_text())
    for t,name in enumerate(TASKS):
        flags, = (args for arm,args in trials(config,t,"smoke") if arm=="population")
        new = run(f,name,flags)
        assert new["ok"]
        data = json.dumps([new["cmd"],records(new["rows"])],sort_keys=True,separators=(",",":"))
        assert hashlib.sha256(data.encode()).hexdigest() == expected[name],name
        matches += sum(x["type"]=="policy" for x in new["rows"])
    emit(f,metadata())
    assert matches == 336
    print("PASS",matches,"pre-refresh records exactly reproduced")


if __name__=="__main__":
    with output(sys.argv[1]) as handle:
        check(handle)
