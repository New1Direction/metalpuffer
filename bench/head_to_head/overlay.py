"""Materialize the small, auditable benchmark overlay. Never edit the engine checkout."""
from __future__ import annotations

from common import BUILD, HERE, ROOT, STOCK, XP, load, read, require, sha

NATIVE = HERE / "native"
PLUGIN = BUILD / "reference_breakout.metal"


def replace(src, old, new, times=1):
    require(src.count(old) == times, f"unexpected source at {old}")
    return src.replace(old, new)


def plugin():
    data = read(BUILD / "libm.json")
    require(sha(BUILD / "libm.bin") == data["sha256"], "corrupt numerical library")
    src = load(STOCK)
    marker = "// breakout.cu:219"
    src = replace(src, marker, load(NATIVE / "fp32.metal") + "\n" + marker)
    for position in ("x", "y"):
        src = replace(src, f"s.ball_{position} < 0.0f", f"pb_negative(s.ball_{position})")
        src = replace(src, f"({position}w - {position}) / v{position};",
                      f"pb_time({position}w, {position}, v{position});")
    src = replace(src, "t_new > 0.0f && t_new <= 1.0f &&\n"
                  "            (t_new < col.t || (t_new == col.t && overlap_new > col.overlap))",
                  "pb_before(t_new, col.t, overlap_new, col.overlap)", 2)
    for name, arg in [("pb_handle_collisions", "reward"),
                      ("pb_calc_paddle_ball_collisions", "collision_info")]:
        pos = src.index(") {", src.index("bool " + name + "("))
        src = src[:pos] + ", device const EpisodeStatsBuf* stats" + src[pos:]
        src = replace(src, f"{name}(s, {arg})", f"{name}(s, {arg}, stats)")
    src = replace(src, "s.ball_vx = precise::sin(angle)", "float2 sc = pb_sincos(angle, stats);\n    s.ball_vx = sc.x")
    src = replace(src, "precise::cos(angle)", "sc.y")
    # A constant angle is folded at compile time. Match C's constant evaluation.
    for fn in ("cos", "sin"):
        u = data[f"launch_{fn}_bits"]
        src = replace(src, f"precise::{fn}(direction)", f"as_type<float>({u}u)")
    PLUGIN.write_text(src)


def add_table(src, parity=False):
    # Append a read-only table to the shared statistics allocation. No ABI
    # fields move. The main game state remains 80 bytes per lane.
    src = '#include "table.hpp"\n' + src
    if parity:
        marker = '#include "parity_core.hpp"'
        src = replace(src, marker, marker + '\n#include "inline.hpp"')
        marker = "const EnvSpec& es = plugin.env_spec;"
        src = replace(src, marker, "h2h_inline(plugin,ctx);\n        " + marker)
        src = replace(src, "newBufferWithLength:sizeof(EpisodeStatsBuf)",
                      "newBufferWithLength:sizeof(EpisodeStatsBuf)+H2H_BYTES")
        marker = "std::memset(stats.contents, 0, sizeof(EpisodeStatsBuf));"
        return replace(src, marker, marker + "\n        h2h_load_math((EpisodeStatsBuf*)stats.contents + 1);")
    src = replace(src, "reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf))",
                  "reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf) + H2H_BYTES)", 2)
    marker = "stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;"
    return replace(src, marker, marker + "\n    h2h_load_math(stats_tensor.ptr<EpisodeStatsBuf>() + 1);", 2)


def materialize():
    plugin()
    (BUILD / "breakout_parity.mm").write_text(add_table(load(XP / "parity/breakout_parity.mm"), True))
    (BUILD / "ppo.mm").write_text(add_table(load(ROOT / "src/ppo.mm")))


if __name__ == "__main__":
    materialize()
