"""Paired process times and final quality changes for the four-task follow-up."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures import plt, theme, export, key, INK, SUB, GOLD, TEAL, NAVY, PALE, RED
from tables import LABELS


def plot(data, out, png):
    tasks = {9:"Same PPO passes", 5:"3 → 2 epochs", 10:"4 → 3 → 2 epochs", 15:"4 → 3 → 2 epochs"}
    if data["screen"]["choice"] != "both" or set(map(int,data["results"])) != set(tasks):
        raise ValueError("Expected the retained kernel and all four tasks")
    theme()
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 7.4),
                                     gridspec_kw={"width_ratios": (1.45, 1)})
    fig.subplots_adjust(left=.185, right=.961, bottom=.162, top=.72, wspace=.19)
    fig.text(.044,.924,"Time and learning quality on the four slowest tasks",
             weight="bold", fontsize=19)
    fig.text(.044,.867,"Base M4    /    512 policies per launch    /    1M decisions each    /    "
             "10 paired launches and 5,120 paired seeds per task", color=SUB, fontsize=11)
    fig.legend(handles=[key("Control", NAVY, "s"), key("New kernel", TEAL),
                        key("Fewer PPO passes", GOLD), key("Target or quality limit", RED, "", "--")],
               ncols=4, loc="center left", bbox_to_anchor=(.034,.813))
    left.set_title("Launch through exit, including evaluation (s)", loc="left", pad=14)
    right.set_title("Change in mean final return (%)", loc="left", pad=14)
    for ax in left, right:
        ax.set_ylim(3.5,-.5)
        ax.set_yticks([])
        ax.tick_params(axis="x", pad=8)
        ax.grid(axis="x")
        for i in [1,3]:
            ax.axhspan(i-.5,i+.5, color=PALE, ec="none", zorder=-5)
    left.set(xlim=(15,43), xticks=[15,20,25,30,35,40])
    right.set(xlim=(-2.20,.22), xticks=[-2,-1.5,-1,-.5,0])
    left.axvline(30, color=RED, ls="--", lw=1.25)
    right.axvline(-2, color=RED, ls="--", lw=1.25)
    right.axvline(0, color=SUB, lw=1)
    for i, (t, label) in enumerate(tasks.items()):
        r = data["results"][str(t)]
        color = TEAL if t == 9 else GOLD
        left.text(-.039, i-.10, LABELS[t], color=INK, ha="right", va="center",
                  transform=left.get_yaxis_transform(), fontsize=11.5, weight="bold")
        left.text(-.039, i+.13, label, color=SUB, ha="right", va="center",
                  transform=left.get_yaxis_transform(), fontsize=9.5)
        f, c = (r["clocks"][k]["exit"] for k in ("fixed","scheduled"))
        if len(f) != 10 or len(c) != 10:
            raise ValueError("Missing timing blocks")
        for j, (x, y) in enumerate(zip(f,c,strict=True)):
            at = i+(j-4.5)*.052
            left.plot([x,y], [at,at], color="#B5C6D3", lw=.9, zorder=1)
            left.scatter(x, at, s=13, color=NAVY, marker="s", zorder=3)
            left.scatter(y, at, s=19, color=color, marker="o", zorder=3)
        left.text(min(c)-.66, i, f"{median(c):.2f}", ha="right", va="center",
                  fontsize=10, weight="bold", color=color)
        left.text(max(f)+.61, i, f"{median(f):.2f}", ha="left", va="center",
                  fontsize=10, weight="bold", color=NAVY)
        result, = (x for x in r["checks"] if x["at"]==1_000_000 and x["reference"]=="fixed")
        ratio = 100*(result["ratio"]-1)
        lo, hi = [100*(x-1) for x in result["intervals"]["return_ratio"]]
        right.hlines(i, lo, hi, color=color, lw=3)
        right.scatter(ratio, i, s=38, color=color, zorder=4)
        value = f"{ratio:+.2f}%" if ratio else "No change"
        right.text(lo-.095, i, value, ha="right", va="center", color=color,
                   weight="bold", fontsize=10.5)
    export(fig, out, "finish30",
           "Each line connects a pair of processes. Labels show median times.  "
           "Return intervals use 20,000 paired bootstrap draws (95%).\n"
           "All non-clock policy records matched on MultiRoom. Other candidates reduced "
           "late optimization, with small but measurable losses.", png)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--png", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot(json.loads(args.json.read_text()), args.out, args.png)
