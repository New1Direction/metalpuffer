"""Generate a diagnostic CPU worker with fixed chunk assignment.

It is linked separately. Never overwrite an existing trainer or use this
executable to report performance. See tests/STATIC_ASSIGNMENT.md.
"""

from common import BUILD, RAW, read, require, sha
from evidence import digest

FOLDER = BUILD / "static"
NEW = FOLDER / "cpu_mingru.mm"
BINARY = FOLDER / "trainer"
DYNAMIC = BUILD / "cpu_mingru.mm"
ARCHIVE = RAW / "static_assignment"


def cyclic(text):
    old = """        for (;;) {
            const uint32_t c = next_chunk.fetch_add(1u, std::memory_order_relaxed);
            if (c >= num_chunks) break;"""
    new = """        const uint32_t first = static_cast<uint32_t>(&ts - states.data());
        const uint32_t count = static_cast<uint32_t>(states.size());
        for (uint32_t c = first; c < num_chunks; c += count) {"""
    require(text.count(old) == 1, "unexpected CPU worker loop")
    return text.replace(old, new)


def prepare():
    FOLDER.mkdir(parents=True, exist_ok=False)
    NEW.write_text(cyclic(DYNAMIC.read_text()))


def snapshot():
    require(NEW.read_text() == cyclic(DYNAMIC.read_text()), "modified worker")
    return {"cpu_mingru.mm": sha(NEW), "trainer": sha(BINARY)}


def cross(dynamic=RAW / "repeatability", fixed=ARCHIVE):
    from repeatability import compare

    before, after = [read(f / "plan.json") for f in (dynamic, fixed)]
    extra = after.pop("cyclic")
    require(
        before == after and "cyclic" not in before,
        "different base artifacts, gate or assignments",
    )
    require(
        extra["trainer"]
        != after["artifacts"]["bench/head_to_head/build/native/trainer"],
        "diagnostic binary was not rebuilt",
    )
    if fixed.resolve() == ARCHIVE.resolve():
        # Reconstruct the CPU source from the pinned file and exact observer
        # substitutions, without building anything or reading the work tree.
        from common import ROOT

        original = (ROOT / "src/cpu_mingru.mm").read_text()
        text = '#include "lag.hpp"\n' + original.replace(
            "    j.done    = true;",
            "    j.done    = true;\n    if (j.kind==MinGruShareKind::Lag) h2h::publish_lag(j.v);",
        )
        require(
            digest(text.encode())
            == before["artifacts"]["bench/head_to_head/build/cpu_mingru.mm"]
            and digest(cyclic(text).encode()) == extra["cpu_mingru.mm"],
            "changed diagnostic sources",
        )
    a, b = [read(f / "runs.json") for f in (dynamic, fixed)]
    for folder in (dynamic, fixed):
        view = compare(folder, before["artifacts"])
        require(read(folder / "summary.json") == view, "different summary")
    control = []
    for task in before["jobs"]:
        key = task["id"]
        x, y = a[key], b[key]
        require(
            x["command"][1:] == y["command"][1:]
            and x["command"][0].endswith("/build/native/trainer")
            and y["command"][0].endswith("/build/static/trainer")
            and x["environment"] == y["environment"],
            "unexpected intervention " + key,
        )
        if task["cpu_share"] == "0":
            control.append(
                x["complete"] and y["complete"] and x["policies"] == y["policies"]
            )
    return {"negative_controls": len(control), "identical": sum(control)}


if __name__ == "__main__":
    prepare()
