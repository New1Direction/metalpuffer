"""Build only into a private, fresh runtime directory."""

from __future__ import annotations

from pathlib import Path

from ..common import BUILDER, HERE, MACHINE, lock, require, run, seal, sha

NATIVE = HERE / "local"


def splice(s, begin, end, text):
    require(s.count(begin) == 1 and end in s, "local met4L source version not supported")
    a = s.index(begin)
    b = s.index(end, a + len(begin))
    return s[:a] + text + "\n" + s[b:]


def streaming_source(root):
    src = (root / "src/dsv2/dsv2_cpu.c").read_text()
    src = splice(src, "static void wmat(", "static void rmsnorm(", "#define wmat ms_wmat")
    src = splice(
        src,
        "    if (s->attn_mode == MN_DSV2_ATTN_EXPAND) {",
        "    wmat(s->y, s->att, w->o,",
        (NATIVE / "attention.inc").read_text(),
    )
    src = splice(
        src,
        "static void moe(",
        "static void ffn(",
        "static void stream_experts(mn_dsv2_state *,int,int);\n#define moe(...) stream_experts(__VA_ARGS__)",
    )
    src = splice(
        src,
        "    if (logits) {",
        "\n    return 0;\n}",
        """    if (logits) {
        rmsnorm(s->xn,s->x+(size_t)(n-1)*H,s->norm->data,1,H,c->rms_norm_eps,H);
        ms_wmat(logits,s->xn,s->lm_head,0,1,H,V);
    }""",
    )
    return src


def build(kind, out, met4l=None):
    out = Path(out).resolve()
    met4l = Path(met4l or Path.home() / "met4L").resolve()
    out.mkdir(parents=True, exist_ok=False)
    binary = out / "inference"
    if kind == "met4l":
        generated = out / "stream_model.inc"
        seal(generated, streaming_source(met4l).encode())
        headers = [
            generated,
            NATIVE / "attention.inc",
            met4l / "include/metalneon.h",
            met4l / "include/mn_dsv2.h",
            met4l / "src/dsv2/dsv2_cpu.c",
            met4l / "src/dsv2/dsv2_quant_verified.h",
        ]
        files = [NATIVE / "stream.c", met4l / "src/dsv2/dsv2_file.c"]
        cmd = [
            "clang",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-I",
            met4l / "include",
            "-I",
            out,
            *files,
            "-framework",
            "Accelerate",
            "-o",
            binary,
        ]
    elif kind == "apple":
        files = [HERE / "LocalModel.swift"]
        headers = []
        cmd = ["swiftc", "-parse-as-library", "-O", *files, "-o", binary]
    elif kind == "gguf":
        prefix = Path("/opt/homebrew")
        headers = [prefix / "include/llama.h"]
        files = [NATIVE / "gguf.cpp"]
        cmd = [
            "clang++",
            "-std=c++17",
            "-O2",
            "-I",
            prefix / "include",
            "-L",
            prefix / "lib",
            *files,
            "-lllama",
            "-lggml",
            "-o",
            binary,
        ]
    else:
        raise ValueError("unrecognized local backend")
    with lock(MACHINE) as m, lock(BUILDER, wait=True) as h:
        run(cmd, out, out / "build.log", pass_fds=(m.fileno(), h.fileno()))
    binary.chmod(0o500)
    manifest = dict(
        kind=kind,
        inputs={str(f): sha(f) for f in headers + files},
        binary=str(binary),
        hash=sha(binary),
        cmd=list(map(str, cmd)),
    )
    if kind == "met4l":
        manifest["hot_slots_per_layer"] = 8
    seal(out / "runtime.json", manifest)
    return manifest
