"""Create instrumented copies of pinned files with context-checked replacements."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import BUILD, HERE, ROOT, load, require
from overlay import add_table, replace


def scoped(shader, kernel, old, new):
    begin = shader.index("kernel void " + kernel + "(")
    end = shader.index("\n}", begin)
    return shader[:begin] + replace(shader[begin:end], old, new) + shader[end:]


def matched_nn(shader):
    # Plain FP32 path only. Leave the scalar parameter slots allocated, but
    # initialize them to zero, zero their gradients before clipping and skip
    # the non-matrix Adam update. Check all of them at each export.
    shader = scoped(
        shader, "bias_silu_fwd", "out[idx] = u * s;", "out[idx] = pre[idx];"
    )
    shader = scoped(
        shader,
        "bias_silu_bwd",
        "du[idx] = dy[idx] * s * (1.0f + u * (1.0f - s));",
        "du[idx] = dy[idx];",
    )
    shader = scoped(shader, "reduce_bias_p2", "db[d] = sum * p.scale;", "db[d] = 0.0f;")
    for phase in ("step_fwd", "scan_fwd", "scan_bwd"):
        x = (
            "blk_proj[p_base + H + h] + b_blk[H + h]"
            if phase == "step_fwd"
            else "blk_proj[p_idx + H + h] + bh"
        )
        shader = scoped(
            shader,
            "mingru_highway_" + phase,
            "float h_tilde = tanh(" + x + ");",
            "float candidate = " + x + ";\n"
            "        float h_tilde = candidate >= 0.0f ? candidate + 0.5f : mp_sigmoid(candidate);",
        )
    return scoped(
        shader,
        "mingru_highway_scan_bwd",
        "(dh * z) * (1.0f - h_tilde * h_tilde)",
        "(dh * z) * (candidate >= 0.0f ? 1.0f : h_tilde * (1.0f - h_tilde))",
    )


def main_entry(source):
    marker = "int main(int argc, char** argv) {"
    return '#include "boundary.hpp"\n' + replace(
        source, marker, marker + "\n    h2h::event('E');"
    )


def metal():
    worker = load(ROOT / "src/cpu_mingru.mm")
    worker = '#include "lag.hpp"\n' + replace(
        worker,
        "    j.done    = true;",
        "    j.done    = true;\n    if (j.kind==MinGruShareKind::Lag) h2h::publish_lag(j.v);",
    )
    (BUILD / "cpu_mingru.mm").write_text(worker)
    for mode in ("matched", "native"):
        output = BUILD / mode
        output.mkdir(exist_ok=True)
        ppo = add_table(load(ROOT / "src/ppo.mm"))
        ppo = '#include "lag.hpp"\n#include "boundary.hpp"\n' + ppo
        marker = "    const double t_global_start = now_sec();"
        ppo = replace(
            ppo,
            marker,
            """    {
        auto ready = [ctx.queue commandBuffer];
        [ready commit];
        [ready waitUntilCompleted];
        if (ready.error) std::abort();
    }
    h2h::event('I');
"""
            + marker,
        )
        ppo = replace(
            ppo,
            "return cfg.save_every_iters > 0u && iters_done > 0u && (iters_done % cfg.save_every_iters) == 0u;",
            "return h2h::due(iters_done);",
        )
        pos = ppo.index("    auto save_periodic =")
        end = ppo.index("\n    };", pos)
        checkpoint = replace(
            ppo[pos:end],
            "[fence waitUntilCompleted];",
            """[fence waitUntilCompleted];
        if (fence.error) std::abort();
        if (mg_lag_prev_v) {
            h2h::event('G',iters_done);
            h2h::wait_lag(mg_lag_prev_v);
        }
        h2h::event('C',iters_done);
        if (iters_done == 7u && getenv("H2H_THERMAL")) { h2h::event('R',iters_done); return; }""",
        )
        ppo = ppo[:pos] + checkpoint + "\n        h2h::saved(iters_done);" + ppo[end:]
        marker = "    dist.close();\n    if (prof_on) {"
        ppo = replace(ppo, marker, "    h2h::event('D',m.iteration);\n" + marker)
        # The same final checkpoint was already written by save_periodic.
        pos = ppo.index("    if (!cfg.save_path.empty()) {", ppo.index(marker))
        ppo = ppo[:pos] + ppo[pos:].replace(
            "if (!cfg.save_path.empty()) {",
            "if (!cfg.save_path.empty() && !h2h::due(m.iteration)) {",
            1,
        )
        if mode == "matched":
            # Identity ordering of rows, same as CUDA's slice_rows(dest_off).
            ppo = replace(
                ppo,
                """                for (uint32_t i = B_train - 1u; i > 0u; --i) {
                    uint32_t j = pcg32_bounded(&host_rng, i + 1u);
                    std::swap(p[i], p[j]);
                }""",
                "",
            )
        (output / "ppo.mm").write_text(ppo)
        (output / "main.mm").write_text(main_entry(load(ROOT / "src/main.mm")))
        for trace in (False, True):
            shaders = (output / "trace" if trace else output) / "shaders"
            shutil.copytree(ROOT / "shaders", shaders, dirs_exist_ok=True)
            nn = shaders / "puffernet.metal"
            shader = load(nn)
            if mode == "matched":
                shader = matched_nn(shader)
            if trace:
                marker = "sample_from_head_outputs(head_out, log_std, action_masks, rngs, actions, logprobs, values, val, b, p);"
                shader = replace(
                    shader,
                    marker,
                    marker
                    + """
        for (uint k=0; k<3; ++k) logprobs[p.B + b*3u + k] = head_out[k];""",
                    2,
                )
            nn.write_text(shader)
            if mode == "matched":
                opt = shaders / "opt.metal"
                opt.write_text(
                    replace(
                        load(opt),
                        "    const uint adam_tg  = gid - mp.num_mats;",
                        "    return; // all trainable parameters are matrices\n"
                        "    const uint adam_tg  = gid - mp.num_mats;",
                    )
                )


def cuda(checkout):
    # Dedicated build tree. Keep the upstream git clone pristine and pin-checked.
    dst = BUILD / "cuda"
    dst.mkdir(exist_ok=True)
    for name in ("src", "vendor", "config"):
        shutil.copytree(checkout / name, dst / name, dirs_exist_ok=True)
    for name in ("ocean", "resources"):
        link = dst / name
        if not link.exists():
            link.symlink_to((checkout / name).resolve(), target_is_directory=True)
        require(link.resolve() == (checkout / name).resolve(), "unexpected build link")
    shutil.copy2(checkout / "build.sh", dst)
    shutil.copy2(HERE / "native/boundary.hpp", dst / "src")
    src = main_entry(load(checkout / "src/pufferl.cu"))
    fence = "if (cudaDeviceSynchronize() != cudaSuccess) std::abort();"
    loop = "    for (long epoch = 0; epoch < train_epochs; epoch++) {"
    src = replace(src, loop, f"    {fence}\n    h2h::event('I');\n" + loop)
    start = src.index(
        "        if (epoch == train_epochs - 1 || (checkpoint_interval > 0"
    )
    end = src.index("            snprintf(saved_checkpoint", start)
    src = (
        src[:start]
        + """        if (h2h::due(epoch+1)) {
            if (cudaDeviceSynchronize() != cudaSuccess) std::abort();
            h2h::event('C',epoch+1);
            if (epoch+1 == 7 && getenv("H2H_THERMAL")) h2h::event('R',epoch+1);
        }
        if (h2h::due(epoch+1) && (epoch+1 != 7 || !getenv("H2H_THERMAL"))) {
"""
        + src[end:]
    )
    marker = "                puf_save_weights(pufferl, saved_checkpoint);"
    src = replace(
        src,
        marker,
        marker
        + "\n                "
        + fence
        + "\n                h2h::saved(epoch+1);",
    )
    marker = "    int bot_ladder = use_selfplay"
    src = replace(
        src, marker, "    " + fence + "\n    h2h::event('D',train_epochs);\n" + marker
    )
    (dst / "src/pufferl.cu").write_text(src)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", type=Path)
    args = cli.parse_args()
    if args.cuda:
        cuda(args.cuda)
    else:
        metal()
