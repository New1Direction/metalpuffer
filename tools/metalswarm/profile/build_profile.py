#!/usr/bin/env python3
"""Generate disposable probes. Run at the root, passing an empty destination path."""

from pathlib import Path
import sys, subprocess


def replace(s, orig, new):
    if s.count(orig) != 1:
        raise ValueError(orig)
    return s.replace(orig, new)


def make(out):
    out.mkdir(exist_ok=False, parents=True)
    root = Path.cwd()
    xp = root / "bench/cross-platform"
    learn = root / "bench/learning"
    here = Path(__file__).resolve().parent
    hdr = '#define _DARWIN_C_SOURCE\n#include "probe.h"\n'
    s = (root / "runtime/puffernet.h").read_text()
    for old, new in (
        ("// 1. Encoder (4 agents", "BEGIN_P;\n            // 1. Encoder (4 agents"),
        ("// 2. Stacked Blocks", "SEG_P(ENC);\n            // 2. Stacked Blocks"),
        ("threeH, threeH, H, 0);", "threeH, threeH, H, 0); SEG_P(PROJ);"),
        (
            "            // 3. Actor & Critic Heads",
            "            SEG_P(REC);\n            // 3. Actor & Critic Heads",
        ),
        (
            "mp_infer_decode_action(net, states ? &states[bi + r] : NULL, msk, deterministic, o);\n            }",
            "mp_infer_decode_action(net, states ? &states[bi + r] : NULL, msk, deterministic, o);\n            } SEG_P(HEAD);",
        ),
    ):
        s = replace(s, old, new)
    (out / "puffernet.h").write_text(s)
    (out / "policy.c").write_text(hdr + (xp / "eval/eval_policy_mpw.c").read_text())
    s = (xp / "eval/eval_protocol.h").read_text()
    # Sample 1/64 of the action softmax blocks, including their three subtractions, exp calls and sum.
    s = replace(
        s,
        "    for (int a = 0; a < EVAL_ACTIONS; a++) total +=",
        """    int listen = ((pm.slots[ACTIVE]++)&63)==0;
    uint64_t e0 = listen ? stamp() : 0;
    for (int a = 0; a < EVAL_ACTIONS; a++) total +=""",
    )
    s = replace(
        s,
        "    double cum = 0.0;",
        """    if(listen){ pm.slots[EXP_TIME] += stamp()-e0; pm.slots[EXP_N]++; }
    double cum = 0.0;""",
    )
    (out / "eval_protocol.h").write_text(s)

    s = (xp / "eval/breakout_eval.c").read_text()
    for before, seg in [
        ("const Options o = parse(argc, argv);", "BEGIN_P; pm.groups++;"),
        ("char default_ini[4096]", "SEG_P(ARGS);"),
        ("EvalPolicy* pol = eval_policy_open", "SEG_P(INIT);"),
        ("const int n = o.envs;", "SEG_P(LOAD);"),
        ("while (n_active > 0", "SEG_P(RESET);"),
        ("eval_policy_forward(pol, obs, first, logits);", "SEG_P(OBS); pm.slots[PADDED]+=n;"),
        ("for (int i = 0; i < n; i++) {\n            if (active[i] &&", "SEG_P(FORWARD);"),
        ("bref_step_all(actions);", "SEG_P(SAMPLE);"),
        ("const float* term = bref_terminals();", "SEG_P(ENV);"),
        ("}\n    clock_gettime(CLOCK_MONOTONIC, &t1);", "SEG_P(FINISH);"),
        ("if (o.episodes_csv) write_csv", "SEG_P(REPORT);"),
        ("eval_policy_close(pol);", "SEG_P(CSV);"),
        ("return 0;\n}", "SEG_P(RELEASE);"),
    ]:
        s = replace(s, before, seg + "\n    " + before)
    (out / "breakout_eval.c").write_text(s)
    s = (
        (root / "bench/head_to_head/native/shard.c")
        .read_text()
        .replace("int main(", "static int score_groups(")
    )
    (out / "shard_entry.c").write_text(s)
    s = (learn / "queue.c").read_text()
    s = replace(
        s,
        "int main(int argc, char** argv) {",
        """Profile pm;
int main(int argc, char** argv) {
    unsigned long long start=stamp();
    Profile* data=mmap(NULL,32*sizeof(Profile),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANON,-1,0);
    if(data==MAP_FAILED)return 3;
    uint64_t k0=stamp();
    for (int k=0;k<200000;k++) (void)stamp();
    unsigned long long elapsed=stamp()-k0;
    unsigned long long alloc=stamp();""",
    )
    s = replace(
        s, "int started = 0, rc = 0;", "int started = 0, rc = 0; unsigned long long spawn=stamp();"
    )
    s = replace(s, "int r = work(", "pm.begin=stamp(); int r = work(")
    s = replace(s, "_exit(r);", "pm.end=stamp();data[i]=pm; _exit(r);")
    s = replace(s, "while (started) {", "unsigned long long forks=stamp(); while (started) {")
    s = replace(
        s,
        "munmap(next, sizeof(*next));",
        """munmap(next, sizeof(*next));
    fprintf(stderr, "%llu %llu %llu %llu %llu %llu\\n",start,alloc,spawn,forks,(unsigned long long)stamp(),elapsed);
    for(int i=0;i<workers;i++){
        fprintf(stderr,"%llu %llu %llu",data[i].begin,data[i].end,data[i].groups);
        for(int j=0;j<TOTAL;j++)fprintf(stderr," %llu",data[i].slots[j]);
        fprintf(stderr,"\\n");
    }""",
    )
    (out / "probe.c").write_text(hdr + s)
    flags = [
        "cc",
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-I" + str(here),
        "-I" + str(out),
        "-I" + str(xp / "reference"),
        "-I" + str(xp / "eval"),
    ]
    subprocess.run(flags + ["-c", out / "policy.c", "-o", out / "policy.o"], check=True)
    objs = [
        xp / "build" / f"{x}.o" for x in ["breakout_ref_fma", "eval_policy", "eval_policy_puffer"]
    ]
    subprocess.run(
        flags + [out / "probe.c", out / "policy.o", *objs, "-lm", "-o", out / "probe"], check=True
    )


if __name__ == "__main__":
    make(Path(sys.argv[1]))
