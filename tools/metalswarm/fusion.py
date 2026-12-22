"""Compile local agents' typed dependency schedules to new NEON policy kernels.

Only the projection, gate nonlinearity, recurrent state, highway output and
action-head computation can be scheduled. No raw model text reaches a C token.
The reduction dimension always runs forwards in groups of four. The original
dot product, operand order, bias point, activations and first-step masking remain
frozen. Each schedule still needs every independent audit on its own exports.
"""

from __future__ import annotations

from .common import require

GUIDE = (
    "Alternatively write a projection program, e.g. 'fuse2 qzh z h state qg g mix head'. "
    "fuse1/2/4 selects lanes per tile. Combine or reorder projection groups q followed by "
    "letters from zhg once each. Activate z,h,g after projecting each, compute state after z,h, "
    "mix after state,g, then head. Each instruction exactly once. Keep reduction order fixed."
)
REQUIRES = {
    "z": {"qz"},
    "h": {"qh"},
    "g": {"qg"},
    "state": {"z", "h"},
    "mix": {"state", "g"},
    "head": {"mix"},
}
OFFSET = {"z": 0, "h": 32, "g": 64}


def parse(program):
    require(type(program) is str and 0 < len(program) <= 100, "invalid projection program")
    first, *steps = program.split(" ")
    require(first in ("fuse1", "fuse2", "fuse4") and 7 <= len(steps) <= 9, "projection instruction count")
    seen = set()
    for op in steps:
        if op.startswith("q"):
            require(2 <= len(op) <= 4 and all(c in OFFSET for c in op[1:]), "unknown projection group")
            for c in op[1:]:
                require("q" + c not in seen, "projection repeated")
                seen.add("q" + c)
        else:
            require(
                op in REQUIRES and op not in seen and REQUIRES[op] <= seen,
                "missing dependency or repeated instruction",
            )
            seen.add(op)
    require(seen == set(REQUIRES) | {"q" + c for c in OFFSET}, "incomplete kernel")
    return int(first[-1]), steps


def project(gates):
    """Share input loads between any projection nodes grouped by the author."""
    declarations = []
    products = []
    reductions = []
    for name in gates:
        start = OFFSET[name]
        declarations += [f"            float32x4_t q{name}[B], dot_{name}[B][4] = {{0}};"]
        products.append(f"""                    const float32x4_t w_{name}=vld1q_f32(n->W_blk[0]+({start}+col+t)*32+k);
                    #pragma clang loop unroll(full)
                    for(int r=0;r<B;++r)
                        dot_{name}[r][t]=vfmaq_f32(dot_{name}[r][t],w_{name},in[r]);""")
        reductions.append(f"""                q{name}[r]=vaddq_f32(vld1q_f32(n->b_blk[0]+{start}+col),
                    mp_infer_hsum4_neon(dot_{name}[r][0],dot_{name}[r][1],dot_{name}[r][2],dot_{name}[r][3]));
#ifdef CHECK_BITS
                if(memcmp(&q{name}[r],ref_q+(base+r)*96+{start}+col,4*sizeof(float))) {{
                    fprintf(stderr,"fused projection bits differ\\n");
                    _exit(77);
                }}
#endif""")
    return "\n".join(
        declarations
        + [
            """            #pragma clang loop unroll(disable)
            for(int k=0;k<32;k+=4) {
                float32x4_t in[B];
                #pragma clang loop unroll(full)
                for(int r=0;r<B;++r) in[r]=vld1q_f32(x+(base+r)*32+k);
                #pragma clang loop unroll(full)
                for(int t=0;t<4;++t) {"""
        ]
        + products
        + [
            """                }
            }
            #pragma clang loop unroll(full)
            for(int r=0;r<B;++r) {"""
        ]
        + reductions
        + ["            }"]
    )


def emit(program):
    batch, nodes = parse(program)
    code = [
        f"""        // Generated from a checked MinGRU dependency schedule.
        enum {{ B={batch} }};
#ifdef CHECK_BITS
        float ref_q[4*96];
        mp_infer_gemm4_neon(n->W_blk[0],n->b_blk[0],expected,32,ref_q,96,96,32,0);
#endif
        for(int base=0;base<4;base+=B) {{
            float32x4_t actor[B][3] = {{0}};
            const float32x4_t one=vdupq_n_f32(1.0f);
            for(int col=0;col<32;col+=4) {{"""
    ]
    for node in nodes:
        if node.startswith("q"):
            code.append(project(node[1:]))
            continue
        declaration = ""
        if node in OFFSET:
            func = "mp_infer_tanh4_neon" if node == "h" else "mp_infer_sigmoid4_neon"
            operation = f"q{node}[r]={func}(q{node}[r]);"
        elif node == "state":
            declaration = "            float32x4_t state[B];\n"
            operation = """float *slot=p->state[i+base+r]+col;
                float32x4_t old=first[i+base+r]?vdupq_n_f32(0):vld1q_f32(slot);
                state[r]=vfmaq_f32(vmulq_f32(vsubq_f32(one,qz[r]),old),qz[r],qh[r]);
                vst1q_f32(slot,state[r]);"""
        elif node == "mix":
            declaration = "            float32x4_t mixed[B];\n"
            operation = """float32x4_t shortcut=vld1q_f32(x+(base+r)*32+col);
                mixed[r]=vfmaq_f32(vmulq_f32(vsubq_f32(one,qg[r]),shortcut),qg[r],state[r]);"""
        else:
            require(node == "head", "unknown output")
            operation = """#pragma clang loop unroll(full)
                for(int a=0;a<3;++a)
                    actor[r][a]=vfmaq_f32(actor[r][a],vld1q_f32(n->W_actor+a*32+col),mixed[r]);"""
        code.append(
            declaration
            + """            #pragma clang loop unroll(full)
            for(int r=0;r<B;++r) {
                """
            + operation
            + "\n            }"
        )
    code.append("""            }
            for(int r=0;r<B;++r)
                for(int a=0;a<3;++a)
                    logits[(i+base+r)*3+a]=n->b_actor[a]+mp_infer_hsum_neon(actor[r][a]);
        }""")
    return "\n".join(code)


def translate(source, program):
    """Replace exactly the native policy region. Preserve encoder and audit hooks."""
    declaration = "float x[4*32], q[4*96], h[4*32];"
    begin = "        projection(n->W_blk[0], n->b_blk[0], x, q);"
    end = "        mp_infer_gemm4_neon(n->W_actor, n->b_actor, h, 32, logits+i*3, 3, 3, 32, 0);"
    require(all(source.count(x) == 1 for x in (declaration, begin, end)), "policy source drift")
    left = source.index(begin)
    right = source.index(end, left) + len(end)
    result = source[:left] + emit(program) + source[right:]
    return result.replace(declaration, "float x[4*32];")
