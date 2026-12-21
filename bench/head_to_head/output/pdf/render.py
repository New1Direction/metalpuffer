"""Optional typesetting only. Training, verification and SVGs use no PDF packages.

Use Python 3.13 with ReportLab 5.1.3. Vector plots read the archived seed
estimates directly. The study inventory includes the reviewed PDF.
"""

import argparse
import json
import os
from pathlib import Path
import reportlab
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE = Path(__file__).resolve().parents[2]


def load(p):
    return json.loads((HERE / p).read_text())


DATA = load("derived/summary.json")
M = DATA["metal"]["confirm"]
T = DATA["metal"]["thermal"]
PIN = load("manifests/sources.json")
if DATA["paired"] or "cuda" in DATA or any(M[k]["complete"] != 30 for k in "ABH"):
    raise ValueError("This brief describes the archived single-system study only.")
fonts = Path(reportlab.__file__).resolve().parent / "fonts"
for k, f in (("R", "Vera.ttf"), ("B", "VeraBd.ttf")):
    pdfmetrics.registerFont(TTFont(k, str(fonts / f)))
W, H = 612, 792
L, R = 43, 569
INK, MUTED, GRID, PALE, WHITE = "#122c3c", "#425f71", "#cddde2", "#f0f5f6", "#ffffff"
BLUE, TEAL, RUST = "#3756a9", "#007660", "#aa490d"
COLOR = dict(A=BLUE, B=TEAL, H=RUST)
DASH = dict(A=[], B=[6, 2.5], H=[1.5, 2])
NAMES = dict(A="A   Matched FP32", B="B   Selected native", H="H   Fixed recipe")


def line(x, y, x2, y2, color=GRID, width=0.55, dash=()):
    doc.saveState()
    doc.setStrokeColor(HexColor(color))
    doc.setLineWidth(width)
    doc.setDash(dash)
    doc.line(x, H - y, x2, H - y2)
    doc.restoreState()


def rect(x, y, w, h, c):
    doc.setFillColor(HexColor(c))
    doc.rect(x, H - y - h, w, h, fill=1, stroke=0)


def dot(x, y, c, r=1.7):
    doc.setFillColor(HexColor(c))
    doc.circle(x, H - y, r, fill=1, stroke=0)


def txt(x, y, s, fs=10, c=INK, font="R", align="l", limit=None):
    w = pdfmetrics.stringWidth(s, font, fs)
    if limit and w > limit:
        raise ValueError(f"Line {s} has {w:.1f} pt for {limit:.1f} pt")
    start = x - w if align == "r" else x - w / 2 if align == "c" else x
    if start < 16 or start + w > W - 16:
        raise ValueError(f"Margins {s}")
    doc.setFillColor(HexColor(c))
    doc.setFont(font, fs)
    doc.drawString(start, H - y, s)
    return start + w


def heading(y, s):
    txt(L, y, s, 13, INK, "B", limit=R - L)


def para(y, s, x=L, w=R - L, fs=10, leading=14.5, c=MUTED, font="R", end=743):
    words = s.split()
    row = ""
    for word in words:
        option = (row + " " + word).strip()
        if row and pdfmetrics.stringWidth(option, font, fs) > w:
            txt(x, y, row, fs, c, font, limit=w)
            row = ""
            y += leading
        row = (row + " " + word).strip()
    txt(x, y, row, fs, c, font, limit=w)
    if y > end:
        raise ValueError(f"Paragraph ends at {y}, expected {end}: {s[:52]}")
    return y


def chapter(i, section, title, deck):
    doc.bookmarkPage("page" + str(i))
    doc.addOutlineEntry(section, "page" + str(i))
    rect(L, 29, 12, 3, TEAL)
    txt(L + 20, 34, "REINFORCEMENT LEARNING   /   BREAKOUT", 8.4, TEAL, "B")
    txt(R, 34, "20-21 DEC 2026     /     PROTOCOL V2", 8, MUTED, "B", "r")
    line(L, 46, R, 46, INK, 0.8)
    txt(L, 82, title, 23.5, INK, "B", limit=R - L)
    para(108, deck, fs=11.2, c=INK, leading=16.2, end=143)
    line(L, 749, R, 749, INK, 0.8)
    txt(
        L,
        766,
        "METALPUFFER   /   M4  " + chr(183) + "  " + section.upper(),
        8,
        MUTED,
        "B",
    )
    txt(R, 766, f"{i:02}   /   07", 8.5, INK, "B", "r")


def table(y, headers, rows, edges, dy=22, fs=9.2, highlight=-1, by_arm=False):
    # A left label followed by right-aligned data columns.
    assert len(headers) == len(edges)
    rect(L, y - 14, R - L, dy, INK)
    for i, row in enumerate([headers, *rows]):
        yy = y + i * dy
        if i == highlight + 1 and i > 0:
            rect(L, yy - 14, R - L, dy, "#e3f4ee")
        if i:
            line(L, yy - 14 + dy, R, yy - 14 + dy, GRID)
        for j, val in enumerate(row):
            lim = (
                edges[1] - edges[0] - 8
                if j == 0
                else edges[1] - edges[0] - pdfmetrics.stringWidth(row[0], "B", fs) - 10
                if j == 1
                else edges[j] - edges[j - 1] - 8
            )
            shade = (
                WHITE if i == 0 else (COLOR["ABH"[i - 1]] if by_arm and j == 0 else INK)
            )
            txt(
                edges[j],
                yy,
                val,
                fs if i else min(8.3, fs),
                shade,
                "B" if j == 0 or not i else "R",
                "l" if not j else "r",
                lim,
            )


def legend(y):
    for k, x in zip("ABH", (L, L + 172, L + 372)):
        line(x, y - 3, x + 24, y - 3, COLOR[k], 2.2, DASH[k])
        txt(x + 30, y, NAMES[k], 8.6, COLOR[k], "B")


def point_chain(points, k, markers=False, width=2):
    for i in range(1, len(points)):
        line(*points[i - 1], *points[i], COLOR[k], width, DASH[k])
    if markers:
        for x, y in points:
            dot(x, y, COLOR[k], 2.25)


def metric(k, m, stat="median", thermal=False):
    return (T if thermal else M)[k]["metrics"][m][stat]


def target(k, t=700, clock="train_s"):
    return M[k]["thresholds"][str(t)][clock]["km"]


def hits(k, t):
    return M[k]["thresholds"][str(t)]["train_s"]["success"]["k"]


def interval(row):
    return f"{row['median']:.3f}  [{row['lo']:.3f}, {row['hi']:.3f}]"


def link(x, y, s, url):
    x2 = txt(x, y, s, 9, BLUE, "B")
    doc.linkURL(url, (x, H - y - 1, x2, H - y + 10), relative=0, thickness=0)
    line(x, y + 2, x2, y + 2, BLUE, 0.5)


def primary():
    chapter(
        1,
        "Findings",
        "Breakout on an Apple M4",
        "MetalPuffer learned PufferLib's GPU Breakout from scratch. The selected recipe reached 700 raw points in 3.938 s of training and 5.661 s from launch through verification. No authorized RTX 5090 was available for a fresh comparison.",
    )
    rect(L, 163, R - L, 55, PALE)
    rect(L, 163, 3, 55, TEAL)
    para(
        181,
        "All 30 final policies in each M4 arm exceeded 700 on the independent CPU evaluator. The stock Metal environment failed replay. The measurements use a corrected build that matched the Mac reference. No cross-system ranking is established.",
        x=L + 13,
        w=500,
        fs=9.4,
        leading=13.2,
        c=INK,
        end=211,
    )
    heading(246, "Three training workloads on the same system")
    rows = []
    for k in "ABH":
        rows.append(
            [
                NAMES[k],
                f"{metric(k, 'steady_sps') / 1e6:.3f}",
                f"{target(k)['median']:.3f}",
                f"{target(k, clock='verified_s')['median']:.3f}",
                f"{metric(k, 'final_score', 'mean'):.2f}",
            ]
        )
    table(
        275,
        ["Workload", "M steps/s", "Train to 700, s", "Verified, s", "Final points"],
        rows,
        [L + 7, 264, 374, 465, R - 7],
        dy=21,
        by_arm=True,
    )
    para(
        365,
        "Rates are medians after seven rollouts. Times are Kaplan-Meier medians at the first qualifying checkpoint. Final points are means across 30 training seeds with 1,024 evaluation games per seed. Maximum score is 864.",
        fs=8.6,
        leading=12.2,
        end=390,
    )
    heading(414, "Mean raw score by environment steps")
    legend(434)
    left, right, top, bottom = 78, 557, 451, 593

    def sx(m):
        return left + m / 100 * (right - left)

    def sy(n):
        return bottom - n / 864 * (bottom - top)

    for val in (0, 200, 400, 600, 700, 864):
        line(
            left,
            sy(val),
            right,
            sy(val),
            MUTED if val == 700 else GRID,
            0.6,
            [3, 3] if val == 700 else [],
        )
        txt(
            left - 9,
            sy(val) + 3,
            str(val),
            8.5,
            INK if val == 700 else MUTED,
            "B" if val == 700 else "R",
            "r",
        )
    for val in range(0, 101, 20):
        txt(sx(val), bottom + 15, str(val), 8.5, MUTED, align="c")
    txt(
        (right + left) / 2, bottom + 33, "Agent decisions, millions", 9, MUTED, "B", "c"
    )
    for k in "ABH":
        point_chain(
            [(sx(p["steps"] / 1e6), sy(p["score"]["mean"])) for p in M[k]["curve"]],
            k,
            True,
            1.8,
        )
    para(
        648,
        "The fixed recipe reached 700 after 39,976,960 decisions versus 74,973,184 for the selected recipe. Its earlier learning-rate decay and smaller minibatches changed together, so this study cannot isolate their effects.",
        fs=9.9,
        leading=14.2,
        end=684,
    )
    para(
        708,
        "B and H combine Metal rollouts with six CPU training threads. A is a four-layer FP32 adaptation. CUDA update equivalence is unverified. Historical GPU timings and the built-in 37-feature game are excluded.",
        fs=8.9,
        leading=12.8,
        end=737,
    )
    doc.showPage()


def timing():
    chapter(
        2,
        "Learning speed",
        "When did policies reach 700?",
        "A hit requires a checkpoint whose mean raw score reaches the target. Active time ends at the synchronized training boundary. Verified time starts at process launch and includes every preceding CPU evaluation and checkpoint.",
    )
    heading(170, "Fraction of seeds reaching 700")
    legend(191)
    for i, (x, cap, keys) in enumerate([(74, 5, "BH"), (347, 40, "A")]):
        width = 207
        top, bottom = 219, 337
        txt(
            x,
            209,
            "Native and fixed recipe" if not i else "Matched FP32",
            8.6,
            INK,
            "B",
        )

        def posx(v):
            return x + v / cap * width

        def posy(v):
            return bottom - v * (bottom - top)

        for p in [0, 0.25, 0.5, 0.75, 1]:
            line(x, posy(p), x + width, posy(p), GRID)
            txt(x - 7, posy(p) + 2.6, f"{p:.0%}", 7.4, MUTED, align="r")
        for j in range(6):
            tick = cap * j / 5
            txt(posx(tick), bottom + 14, f"{tick:g}", 8, MUTED, align="c")
        for k in keys:
            prev = 0
            pts = [(x, bottom)]
            for sec, surv, _, _ in M[k]["thresholds"]["700"]["train_s"]["survival"]:
                pts.extend([(posx(sec), posy(prev)), (posx(sec), posy(1 - surv))])
                prev = 1 - surv
            pts.append((posx(cap), posy(prev)))
            point_chain(pts, k, False, 1.9)
            dot(posx(target(k)["median"]), posy(0.5), COLOR[k], 2.6)
    txt(
        W / 2,
        373,
        "Active training seconds   /   Different horizontal scales",
        9,
        MUTED,
        "B",
        "c",
    )
    heading(403, "Median seconds to independently evaluated targets")
    rows = []
    for t in (100, 300, 500, 700, 800):
        rows.append(
            [
                f"{t}",
                *[f"{target(k, t)['median']:.3f}" for k in "ABH"],
                f"{target('B', t, 'verified_s')['median']:.3f}",
                " / ".join(str(hits(k, t)) for k in "ABH"),
            ]
        )
    table(
        430,
        ["Score", "A active", "B active", "H active", "B verified", "Hits A / B / H"],
        rows,
        [L + 7, 169, 244, 319, 421, R - 7],
        dy=20.7,
        highlight=3,
    )
    para(
        560,
        "Each denominator is 30 training seeds. Unsuccessful observations are right-censored at the last valid check. At 800 there were one, three and two censored seeds for A, B and H respectively. All seeds reached 700.",
        fs=8.7,
        leading=12.3,
        end=590,
    )
    heading(613, "Time to 700 with 95% confidence intervals")
    rows = []
    for k in "ABH":
        rows.append(
            [
                k,
                interval(target(k)),
                interval(target(k, clock="verified_s")),
                f"{M[k]['training_log']['700']['km']['median']:.3f}",
            ]
        )
    table(
        640,
        [
            "Arm",
            "Active training, s",
            "Launch through verification, s",
            "Training log, s",
        ],
        rows,
        [L + 7, 245, 452, R - 7],
        dy=19.9,
        fs=8.8,
    )
    para(
        724,
        "The training log uses its own cadence and population. Intervals invert the Kaplan-Meier survival bounds. A first hit can precede a decline. Final scores are reported separately.",
        fs=8.5,
        leading=12,
        end=739,
    )
    doc.showPage()


def resources():
    chapter(
        3,
        "Clocks and resources",
        "What the clocks include",
        "The selected workload sustained 19.047 million decisions per second across ten consecutive processes. Its median fresh process took 9.023 s to finish the full 100M budget, including live evaluation. Both figures come from the M4.",
    )
    heading(171, "Elapsed seconds per confirmation process")
    items = [
        ("Launch through initialization", "startup_s"),
        ("Active training", "active_s"),
        ("Checkpoint writes", "checkpoint_s"),
        ("Policy conversion", "export_s"),
        ("CPU evaluation", "eval_s"),
        ("Launch through exit", "cold_s"),
    ]
    rows = [[label, *[f"{metric(k, key):.4f}" for k in "ABH"]] for label, key in items]
    table(
        199,
        ["Median time", "A", "B", "H"],
        rows,
        [L + 7, 361, 461, R - 7],
        dy=20,
        highlight=5,
    )
    para(
        343,
        "Medians need not add. The trainer waits for the GPU and deferred CPU gradients at each boundary. The application pipeline cache was disabled. OS and driver caches could stay warm. Rebuilding the trainers from source took 19.87 s.",
        fs=9.3,
        leading=13.2,
        end=383,
    )
    heading(404, "Steady throughput and sustained operation")
    # Common rate scale across workloads. Lines show the two separate cohorts.
    for x, c, label in [
        (L, BLUE, "Confirmation, 30 seeds"),
        (L + 225, TEAL, "Consecutive block, 10 seeds"),
    ]:
        rect(x, 418, 12, 7, c)
        txt(x + 17, 425, label, 8.5, INK)
    for i, k in enumerate("ABH"):
        y = 446 + i * 34
        txt(L, y + 10, NAMES[k], 9.2, COLOR[k], "B")
        for j, clr in enumerate([BLUE, TEAL]):
            rate = metric(k, "steady_sps", thermal=bool(j)) / 1e6
            length = rate * 16.2
            rect(174, y + j * 12, 324, 7, PALE)
            rect(174, y + j * 12, length, 7, clr)
            txt(R - 7, y + j * 12 + 7, f"{rate:.3f}M", 8.7, INK, "B", "r")
    para(
        556,
        "Bars start at zero and share a 20M decisions/s scale. Consecutive runs deferred scoring until the ten-run block ended. Their last three rates relative to the first three changed by -0.45% for A, -0.88% for B and -2.76% for H.",
        fs=8.6,
        leading=12.2,
        end=584,
    )
    rows = []
    for k in "ABH":
        rows.append(
            [
                k,
                f"{metric(k, 'active_avg_W', 'mean', True):.2f}",
                f"{metric(k, 'active_peak_W', 'maximum', True):.2f}",
                f"{metric(k, 'J_per_M', thermal=True):.2f}",
                f"{metric(k, 'to_700_J'):.1f}",
                f"{metric(k, 'footprint_bytes', 'maximum') / 2**20:.1f}",
            ]
        )
    table(
        609,
        ["Arm", "Avg W", "Peak W", "J / M steps", "J to verified 700", "Peak MiB"],
        rows,
        [L + 7, 150, 234, 335, 462, R - 7],
        dy=19.5,
        fs=8.8,
    )
    para(
        694,
        "Power and median J per million steps use sustained blocks. Median energy to 700 and maximum trainer footprint use confirmation. PSTR is an uncalibrated system sensor with slow refresh. No AC wall meter or comparable RTX system energy was available.",
        fs=9.25,
        leading=13.4,
        end=737,
    )
    doc.showPage()


def parity():
    chapter(
        4,
        "Environment fidelity",
        "Which Breakout did the agents play?",
        "The authority is PufferLib 5.0's CUDA Breakout. The CPU reference compiles the same source through the physics kernels, with serial launch and storage shims. The simplified MetalPuffer environment is excluded.",
    )
    heading(171, "Replay against the common Mac CPU reference")
    table(
        198,
        ["Per tested build", "Stock", "FP16 fix", "JIT fix", "FP32 fix"],
        [
            ["Discrete differences", "9,278,718", "0", "0", "0"],
            ["Maximum state error", "583.437", "0", "0", "0"],
            ["Maximum observation error", "1.015625", "2.98e-8", "2.98e-8", "0"],
            ["Completed games", "115,760", "74,419", "74,419", "74,419"],
            ["Local eligibility", "Failed", "Passed", "Passed", "Passed"],
        ],
        [L + 7, 309, 394, 476, R - 7],
        dy=21,
        fs=8.9,
    )
    para(
        336,
        "Each build faced the same 30,035,968 transitions. This includes a free run of 12,288 lanes for 1,024 decisions, a resynchronized repeat, 128 lanes for 36,000 decisions and eight edge families. Repeats add no independent samples.",
        fs=9.3,
        leading=13.2,
        end=372,
    )
    heading(398, "The stock port first changed a hit count at decision 46")
    para(
        421,
        "The original port changed ball position on its first free-running decision. The corrected build preserves tiny signed wall distances and matches the host's sine and cosine rounding with a 120 MiB numerical table. It covers every positive binary32 magnitude in [2^-13, 4). Each run pays for loading it. It contains no actions, game states, seeds or policy data.",
        end=486,
    )
    para(
        503,
        "The frozen gate requires exact discrete outcomes. The state error limit is 2^-13 per component, and observations must equal the bf16 features in their destination format. The small FP16 differences above are exact half-storage rounding. No corrected state drift was observed.",
        end=555,
    )
    heading(579, "The host reference can drift too")
    rect(L, 594, R - L, 70, PALE)
    for x, value, s in [
        (L + 14, "145", "First velocity error, step"),
        (L + 192, "4,901", "First score error, step"),
        (L + 366, "230,248", "Discrete differences"),
    ]:
        txt(x, 625, value, 19, RUST, "B")
        txt(x, 646, s, 8.4, INK, "B")
    para(
        689,
        "A Debian x86-64 CPU guest replayed the long tape. A one-unit change in the last place of a float led to different scores. Matching only trig rounding reproduced all eleven Mac signatures in a separate diagnostic. The original host discrepancy remains a failed comparison. This test never invoked a CUDA device.",
        fs=9.45,
        leading=13.7,
        end=737,
    )
    doc.showPage()


def quality():
    chapter(
        5,
        "Scoring and reliability",
        "How reliable were the scores?",
        "Each final score averages 1,024 games. We sampled actions from a double-precision softmax with common draws, zeroed recurrent state at reset and counted the actual score of games truncated at 36,000 decisions.",
    )
    heading(170, "All 90 confirmation finals")
    txt(
        L,
        190,
        "Each dot represents a training seed. The vertical mark is the mean.",
        9,
        MUTED,
    )
    xl, xr, base = 167, 554, 294

    def place(x):
        return xl + (x - 700) / 164 * (xr - xl)

    for x in (700, 740, 780, 820, 864):
        line(place(x), 201, place(x), base, GRID, 0.6)
        txt(place(x), base + 14, str(x), 8.3, MUTED, align="c")
    for i, k in enumerate("ABH"):
        y = 217 + i * 31
        txt(L, y + 3, NAMES[k], 8.8, COLOR[k], "B")
        for j, value in enumerate(sorted(M[k]["final_scores"])):
            dot(place(value), y + ((j * 3) % 7 - 3) * 2.9, COLOR[k], 1.8)
        pos = place(metric(k, "final_score", "mean"))
        line(pos, y - 12, pos, y + 12, INK, 1.5)
    rows = []
    for k in "ABH":
        m = M[k]["metrics"]["final_score"]
        rows.append(
            [
                k,
                f"{m['mean']:.2f}  [{m['mean_ci'][0]:.2f}, {m['mean_ci'][1]:.2f}]",
                f"{m['sd']:.2f}",
                f"{m['minimum']:.2f}",
                f"{M[k]['final_truncations']:,}",
            ]
        )
    table(
        343,
        ["Arm", "Final mean [95%]", "SD", "Minimum", "Truncations"],
        rows,
        [L + 7, 289, 362, 457, R - 7],
        dy=20,
        fs=8.8,
    )
    para(
        428,
        "Intervals use 20,000 bootstrap samples over training seeds. Each arm supplied 30,720 final games. The 30/30 success rate at 700 has a 95% Wilson interval from 88.6% to 100%.",
        fs=9.1,
        leading=13,
        end=459,
    )
    heading(481, "What the independent checks showed")
    parts = [
        (
            "Scoring",
            "Rescoring all 1,927 saved checkpoints reproduced 377,472 episodes on the Mac. Re-exporting each of the 146 completed final policies reproduced its exact bytes.",
        ),
        (
            "Actions",
            "The 598,016 native draws all agreed with native logits. Exported CPU logits changed 256 sampled actions. Every completed final policy met its prespecified inference limits.",
        ),
        (
            "Failures",
            "One tuning run reported a NaN after reaching 700. It remains in the data and blocks paired ratios. The 120 confirmation and sustained runs had no reported NaNs or failures.",
        ),
        (
            "Timing",
            "The entire first attempt was withdrawn when a final CPU minibatch could finish during a pause. New confirmation seeds were reserved for both systems after adding the worker fence.",
        ),
    ]
    for i, (label, s) in enumerate(parts):
        y = 507 + i * 57
        line(L, y - 13, R, y - 13)
        txt(L, y, label, 9.8, TEAL, "B")
        para(y, s, L + 90, R - L - 90, 9.5, 13.4, INK, end=y + 39)
    doc.showPage()


def replication():
    chapter(
        6,
        "Replication checks",
        "Where the same seed stops helping",
        "A clean rebuild reproduced all 31 recorded training inputs. All three FP32 smoke policies matched byte for byte. All twelve hybrid policies changed. The study Mac reproduced every recorded v2 checkpoint score from the saved weights.",
    )
    heading(170, "Training twice with the same inputs")
    para(
        193,
        "Each cell counts identical policy pairs after 16 rollouts. We repeated four architectures on each of three development seeds. The same counts held after seven rollouts. These diagnostic jobs are excluded from all performance estimates.",
        fs=9.6,
        leading=14,
        end=225,
    )
    split = [
        load(f"raw/{name}/summary.json")["by_share"]
        for name in ("repeatability", "static_assignment")
    ]
    rows = []
    for key, label in [
        ("auto", "Automatic"),
        ("0.25", "Fixed 25%"),
        ("0", "CPU sharing off"),
    ]:
        entries = [s[key] for s in split]
        if any(x["same_after_7"] != x["same_after_16"] for x in entries):
            raise ValueError("new repeatability evidence")
        rows.append([label, *[f"{x['same_after_16']} / {x['pairs']}" for x in entries]])
    table(
        255,
        ["CPU share", "Next available worker", "Fixed worker assignment"],
        rows,
        [L + 7, 340, R - 7],
        dy=21,
        fs=9.2,
        highlight=1,
    )
    para(
        348,
        "Workers accumulate gradients separately. Assigning chunks to whichever worker is ready changes how floating-point additions are grouped. At a fixed CPU share, cyclic assignment restored agreement. The measured native trainer keeps automatic sharing and dynamic assignment.",
        fs=9.6,
        leading=14,
        end=389,
    )
    heading(413, "Replaying 3,072 games on macOS and emulated Linux")
    scores = load("raw/host_tests/scores/population.json")["policies"]
    rows = []
    for k in "ABH":
        a = scores[k]["local"]
        rows.append(
            [
                NAMES[k],
                str(a["rows_different"]),
                str(a["scores_different"]),
                f"{a['mean_difference']:+.4f}",
                str(a["maximum_absolute_difference"]),
            ]
        )
    table(
        446,
        ["Final policy", "Changed games", "Score changes", "Mean shift", "Max |shift|"],
        rows,
        [L + 7, 271, 378, 467, R - 7],
        dy=21,
        fs=8.9,
        by_arm=True,
    )
    para(
        538,
        "Each final policy from training seed 241031 played its original 1,024 games under Linux x86-64 emulation. Shifts are Linux minus Mac, in points. Redirecting only the environment's sine and cosine recovered all Mac rows. This one-seed check cannot qualify another platform.",
        fs=9.6,
        leading=14,
        end=580,
    )
    heading(606, "Revisiting the historical evaluator discrepancy")
    para(
        629,
        "The December 16 GPU evaluation reproduced both old scores with the original executable hash. In the old stock Metal game, the MLP scored 15.976 with native evaluation and 16.505 with a CPU policy under the independent protocol. Using the same starts, draws and protocol with GPU logits gave 16.510. Episode populations and sampling accounted for most of this particular difference.",
        fs=9.6,
        leading=14,
        end=693,
    )
    line(L, 710, R, 710)
    para(
        731,
        "See REPLICATION.md, PORTABILITY.md and HISTORY.md for individual games, controls and limitations.",
        fs=8.9,
        c=TEAL,
        font="B",
        end=742,
    )
    doc.showPage()


def audit():
    chapter(
        7,
        "Methods and provenance",
        "How to reproduce the study",
        "Two issues block a paired comparison. No authorized RTX 5090 was available, and one M4 tuning run failed. The offline Linux kit built all nine CUDA variants. None ran on an NVIDIA device.",
    )
    heading(167, "Protocol and hardware")
    para(
        190,
        "The base Mac mini ran macOS 26.5.1 with a 10-core M4 GPU, four performance and six efficiency CPU cores and 16 GiB unified memory. The build used Apple Clang 21.0.0. PufferLib's pinned native trainer requires CUDA. Its standalone CPU player provides no same-M4 training baseline.",
        end=239,
    )
    para(
        266,
        "Each decision advances three simulated frames. Every M4 rollout contains 4,096 environments and 32 decisions per environment. A and B completed 762 rollouts (99,876,864 steps). H completed 419 (54,919,168). The width-32 MinGRU has four layers in A and two in B and H. A and B use two minibatches per rollout. H uses four.",
        end=329,
    )
    para(
        352,
        "The plan fixes three smoke seeds and four candidates per system on three separate tuning seeds. The M4 selection was locked before 30 fresh confirmation seeds, 241031 to 241060. All six workload orders occurred five times. Each thermal block used ten additional consecutive runs.",
        end=401,
    )
    para(
        426,
        "We evaluated at the last complete rollout by 1M decisions, then by every 5M through each budget. Intermediate checkpoints use 128 games. The one-sided 2% non-inferiority test and paired speedup intervals require eligible data on both systems. Neither was calculated.",
        end=477,
    )
    heading(500, "Revisions and review files")
    for i, (key, label, name) in enumerate(
        [
            ("metalpuffer", "MetalPuffer / main", "New1Direction/metalpuffer"),
            ("pufferlib", "PufferLib / 5.0", "PufferAI/PufferLib"),
        ]
    ):
        y = 524 + 21 * i
        h = PIN[key]["head"]
        link(L, y, label, "https://github.com/" + name + "/tree/" + h)
        txt(L + 131, y, h, 9.4, INK, "R")
    para(
        575,
        "These links identify the engine revisions. The offline review kit also includes the benchmark branch, reference implementations, replay inputs, raw policies and episode files. Start in its review directory after checking the archive checksum.",
        end=615,
    )
    rect(L, 622, R - L, 65, PALE)
    for i, s in enumerate(
        [
            "bash restore.sh",
            "python3 metalpuffer/bench/head_to_head/verify.py",
            'bash run_5090.sh --out "$PWD/rtx"',
        ]
    ):
        txt(L + 12, 639 + i * 18, s, 10, INK, "Courier")
    para(
        710,
        "Run the last command only on a provisioned Linux RTX 5090. The script stops at a failed gate. See REPRODUCE.md, ENVIRONMENT_PARITY.md and PORTABILITY.md in bench/head_to_head for full commands, tolerances and negative results.",
        fs=8.8,
        leading=12.3,
        end=740,
    )
    doc.showPage()


def write(file):
    global doc
    # Preserve the first typesetting timestamp across byte-identical exports.
    os.environ["SOURCE_DATE_EPOCH"] = "1797811516"
    doc = canvas.Canvas(str(file), pagesize=(W, H), invariant=1, pageCompression=1)
    doc.setCreator("Breakout study / output/pdf/render.py")
    doc.setTitle("Breakout on an Apple M4 | Reproducibility report")
    doc.setAuthor("Independent benchmark audit")
    doc.setSubject(
        "MetalPuffer training under the pinned PufferLib GPU Breakout protocol"
    )
    for page in (primary, timing, resources, parity, quality, replication, audit):
        page()
    doc.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    write(ap.parse_args().output)
