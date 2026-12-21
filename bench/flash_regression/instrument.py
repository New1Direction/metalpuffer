"""Add scheduling and passive episode probes to an isolated source snapshot."""

from pathlib import Path
import shutil


def change(f, old, new):
    text = f.read_text()
    if text.count(old) != 1:
        raise ValueError(f"unexpected {f.name} context {old!r}")
    f.write_text(text.replace(old, new))


def patch(root):
    if (root / ".git").exists() or (root / "src/replay.hpp").exists():
        raise ValueError("fresh disposable snapshots only")
    src = root / "src"
    shutil.copyfile(Path(__file__).with_name("replay.hpp"), src / "replay.hpp")
    cpu = src / "cpu_ppo.mm"
    split = src / "cpu_share.mm"
    ppo = src / "ppo.mm"
    for f in (cpu, split, ppo):
        f.write_text('#include "replay.hpp"\n' + f.read_text())
    change(
        split,
        "return (p <= 0.0f || gpu >= n_mb) ? n_mb : gpu;",
        "return flash_probe::split(n_mb, static_cast<uint32_t>(kind), (p <= 0.0f || gpu >= n_mb) ? n_mb : gpu);",
    )
    change(
        cpu,
        "void work(Workspace& ts) {",
        """flash_probe::Assignments assignments;
    void work(Workspace& ts) {
        const uint32_t worker = static_cast<uint32_t>(&ts - states.data());
        uint32_t cursor = 0;""",
    )
    change(
        cpu,
        """const uint32_t c = next_chunk.fetch_add(1u, std::memory_order_relaxed);
            if (c >= num_chunks) break;""",
        """uint32_t c;
            if (assignments.t.replay) {
                while (cursor < num_chunks && assignments.wanted[cursor] != worker) ++cursor;
                c = cursor++;
            } else {
                c = next_chunk.fetch_add(1u, std::memory_order_relaxed);
            }
            if (c >= num_chunks) break;
            assignments.actual[c] = static_cast<uint8_t>(worker);""",
    )
    change(
        cpu,
        "m.next_chunk.store(0u, std::memory_order_relaxed);",
        """m.assignments.start(job.n_begin, job.n_end, m.job_chunk, m.num_chunks, threads());
    m.next_chunk.store(0u, std::memory_order_relaxed);""",
    )
    change(
        cpu,
        "// Sum the threads' gradients",
        "m.assignments.finish();\n    // Sum the threads' gradients",
    )
    # Keep both declared metrics and fill the first unused channel with a
    # one-based tag. Zero therefore cannot masquerade as a valid lane.
    change(
        root / "examples/gpu_duel_arena.metal",
        "win0, ko, 0.0f, 0.0f);",
        "win0, ko, float(tid + 1u), 0.0f);",
    )
    change(
        ppo,
        "IterBatchStats bs = drain_episode_stats(ring_end);",
        """flash_probe::observe(stats_tensor.ptr<EpisodeStatsBuf>(), ring_end, last_stats_idx,
                             finished_it, total_iters, B_half);
        IterBatchStats bs = drain_episode_stats(ring_end);""",
    )
