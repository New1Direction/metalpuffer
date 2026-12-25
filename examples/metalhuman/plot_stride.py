"""Render a static, to-scale side projection and contact traces from the test CSVs."""

import csv
from pathlib import Path

INK, TEXT, RULE = "#112b3c", "#426074", "#d9e4e9"
LEFT, RIGHT = "#006da6", "#c65119"
X0, X1 = 126, 1074


def read(path):
    with path.open() as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if [round(r["time_s"]*50) for r in rows] != list(range(240, 289)):
        raise ValueError(f"missing control intervals in {path}")
    return rows


def draw(primary, reference, dest, engine="Metal", seed=104729):
    data = [read(primary), read(reference)]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="850" viewBox="0 0 1200 850">',
           '<title>Measured MetalHuman stride, left and right ground contact</title>',
           '<rect width="1200" height="850" fill="white"/>',
           '<g font-family="Helvetica Neue, Arial, sans-serif">']

    def text(x, y, s, size=17, color=TEXT, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

    def line(x, y, u, v, color=RULE, w=1, dash="none"):
        svg.append(f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{color}" '
                   f'stroke-width="{w:.2f}" stroke-linecap="round" stroke-dasharray="{dash}"/>')

    def xcoord(i):
        return X0 + i/48 * (X1-X0)

    text(52, 49, "MetalHuman", 31, INK, 700)
    text(263, 49, "One walking stride", 31, INK, 400)
    text(52, 82, f"Seed {seed}   /   Trial 0   /   {engine} poses centred on the pelvis   /   50 Hz", 18)
    for x, color, label in [(838, LEFT, "Left"), (979, RIGHT, "Right")]:
        line(x, 45, x+26, 45, color, 10)
        text(x+40, 51, label, 18, INK, 600)
    for x, label, dash in [(838, engine, "none"), (979, "MuJoCo", "6 5")]:
        line(x, 76, x+26, 76, INK, 3, dash)
        text(x+40, 82, label, 17)

    # Actual capsule endpoints and radii, metres. X grows to the right.
    ground, scale = 339, 132
    for frame in range(0, 49, 12):
        row = data[0][frame]
        x = xcoord(frame)
        line(x-84, ground+1, x+84, ground+1, "#8ca8b7", 2)
        for c in (13, 14, 9, 10, 11, 12, 3, 4, 5, 6, 0, 1, 2, 7, 8):
            color = INK if c < 3 else LEFT if c < 9 else RIGHT
            key = f"c{c}_"
            points = []
            for end in ("a", "b"):
                points.extend([x + scale*(row[key+end+"x"]-row["pelvis_x"]),
                               ground - scale*row[key+end+"z"]])
            line(*points, color, 2*scale*row[key+"radius"])
        text(x, 367, f"{row['time_s']:.2f} s", 17, INK, 500, "middle")

    for field, label, top, factor, marks in (
            ("clearance", "Lowest point of each foot  (cm)", 443, 100, (0, 1, 2, 3, 4, 5)),
            ("load", "Mean load per foot  (× body weight)", 661, 1, (0, 0.5, 1, 1.5, 2))):
        text(52, top-23, label, 21, INK, 600)
        peak = max(r[leg+"_"+field]*factor for rows in data for r in rows for leg in ("left","right"))
        if peak > marks[-1]:
            raise ValueError("extend the scale to include all samples")
        def ycoord(v):
            return top + 128*(1-v/marks[-1])
        for mark in marks:
            y = ycoord(mark)
            line(X0, y, X1, y)
            text(X0-18, y+5, str(mark), 15, TEXT, 400, "end")
        for frame in range(0, 49, 12):
            x = xcoord(frame)
            line(x, top, x, top+128)
            text(x, top+156, f"{data[0][frame]['time_s']:.2f} s", 15, TEXT, 400, "middle")
        for i, rows in enumerate(data):
            for leg, color in (("left", LEFT), ("right", RIGHT)):
                xy = " ".join(f"{xcoord(j):.2f},{ycoord(r[leg+'_'+field]*factor):.2f}"
                              for j, r in enumerate(rows))
                dash = "7 5" if i else "none"
                svg.append(f'<polyline points="{xy}" fill="none" stroke="{color}" '
                           f'stroke-width="{2.5 if i else 3.5}" stroke-dasharray="{dash}" '
                           f'stroke-linejoin="round"/>')
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg)+"\n")


if __name__ == "__main__":
    draw(Path("build/stride-metal.csv"), Path("build/stride-mujoco.csv"), Path("build/stride.svg"))
