#!/usr/bin/env python3
"""Draw a paired comparison from verified run records using the repository's report theme."""
import argparse
import csv

import verify_t700 as verify
from analysis import svg


def chart(initial):
    names = ("fresh_main", "fresh_mingru_m4") if initial else ("final_main", "final_candidate")
    arms = [verify.read_arm(verify.HERE, name) for name in names]
    result = verify.validate_fresh(*arms, final=not initial)
    pairs = list(zip(*(arm["runs"] for arm in arms)))
    title = "Breakout on the M4  /  " + ("First fresh trial" if initial else "Final fresh trial")
    subtitle = "Each row compares two policies trained from scratch with the same seed. Each policy played 1,024 CPU evaluation episodes."
    legend = [("Main", "s2", "square"), ("Candidate", "s1", "circle")]
    body = [*svg.legend(24, 79, legend), svg.rule(249, 75, 268, 75, "ref"),
            svg.text(276, 79, "4-second target"), svg.text(24, 111, "Seed", "sub")]
    table = []
    for i, (a, b) in enumerate(pairs):
        body.append(svg.text(49, 139 + 22*i, str(a["seed"]), "tick", "end"))
        table.append((a["seed"], a["train_700_s"], b["train_700_s"], a["eval_score"], b["eval_score"]))
    for idx, (key, heading, label) in enumerate([
            ("train_700_s", "Time to 700", "Seconds  ·  lower is better"),
            ("eval_score", "Mean CPU evaluation score", "Points  ·  higher is better")]):
        box = svg.Box(80 + 428*idx, 123, 368, 22*len(pairs) + 2)
        vals = [run[key] for pair in pairs for run in pair]
        if idx == 0:
            vals.append(4)
        ticks = svg.nice_ticks(min(vals), max(vals), 7)
        scale = svg.Scale(ticks[0], ticks[-1], box.x, box.right)
        body.append(svg.text(box.x, 111, heading, "title"))
        body.extend(svg.x_axis(box, scale, ticks, label, grid=True))
        if idx == 0:
            body.append(svg.rule(scale(4), box.y, scale(4), box.bottom, "ref"))
        for i, (a, b) in enumerate(pairs):
            y = 135 + i*22
            x0, x1 = scale(a[key]), scale(b[key])
            offset = 3 if abs(x0 - x1) < 10 else 0
            body.extend([
                svg.rule(x0, y - offset, x1, y + offset, "axis"),
                svg.marker(x0, y - offset, "dot s2", "square", f"Main {a['seed']} · {a[key]:.3f}"),
                svg.marker(x1, y + offset, "dot s1", "circle", f"Candidate {b['seed']} · {b[key]:.3f}"),
            ])
    desc = (f"Candidate median time {result['median_s']:.3f} seconds, "
            f"median difference {result['median_diff']:+.3f} seconds, "
            f"mean CPU score difference {result['eval_score']['mean_diff']:+.2f} points.")
    dest = verify.HERE / "profiles" / ("pairs_501" if initial else "pairs_601")
    dest.with_suffix(".svg").write_text(svg.document(910, 441, title, subtitle, desc, body))
    with dest.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "main_s", "candidate_s", "main_score", "candidate_score"])
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="plot the first trial instead")
    chart(parser.parse_args().holdout)
