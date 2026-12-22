#!/usr/bin/env python3
"""Deterministic publication figures from audited JSON. No extrapolation."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from tables import LABELS, checked

INK = "#132F47"
SUB = "#496075"
GRID = "#DDE5ED"
PALE = "#F4F8FB"
TEAL = "#007F77"
NAVY = "#2158A2"
GOLD = "#B75913"
RED = "#AF3255"
VIOLET = "#7249A8"
PINK = "#BA4978"
COLORS = (NAVY,TEAL,VIOLET,GOLD,RED,"#52632A")
MAIN = (1,3,4,5,8,6)


def theme():
    mpl.rcParams.update({
        "font.family":"DejaVu Sans","font.size":10.5,"text.color":INK,
        "axes.labelcolor":SUB,"axes.titlecolor":INK,"axes.titleweight":"bold",
        "axes.titlesize":11.5,"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.bottom":False,"axes.spines.left":False,"axes.axisbelow":True,
        "xtick.color":SUB,"ytick.color":SUB,"xtick.labelsize":9.5,"ytick.labelsize":9.5,
        "xtick.major.size":0,"xtick.minor.size":0,"ytick.major.size":0,"ytick.minor.size":0,
        "legend.frameon":False,"legend.fontsize":10,"legend.handlelength":1.6,
        "grid.color":GRID,"grid.linewidth":.7,"svg.fonttype":"none","svg.hashsalt":"M4-study",
        "pdf.fonttype":42,"axes.unicode_minus":False})


def header(fig,title,subtitle):
    fig.text(.045,.956,title,ha="left",va="top",weight="bold",fontsize=20)
    fig.text(.045,.903,subtitle,ha="left",va="top",color=SUB,fontsize=11)


def export(fig,dest,stem,note,png):
    fig.text(.045,.033,note,ha="left",va="bottom",color=SUB,fontsize=9.5)
    svg = dest/(stem+".svg")
    fig.savefig(svg,metadata={"Date":None,"Creator":"MetalPuffer"})
    svg.write_text("".join(line.rstrip()+"\n" for line in svg.read_text().splitlines()))
    if png:
        fig.savefig(dest/(stem+".png"),dpi=150)
    plt.close(fig)


def key(label,color,marker="o",line="none"):
    return Line2D([],[],label=label,color=color,marker=marker,linestyle=line,markersize=6,lw=1.9)


def quality(rows,dest,png):
    fig,ax = plt.subplots(1,3,figsize=(14,9),gridspec_kw=dict(width_ratios=(1.25,1.14,1.05)))
    fig.subplots_adjust(left=.175,bottom=.113,top=.774,right=.97,wspace=.22)
    header(fig,"How often did the trained policies win?",
           "Apple M4   /   512 independent PPO policies per task   /   100 held-out episodes per policy at each checkpoint")
    fig.legend(handles=[key("100K decisions",GOLD,"s"),key("1M decisions",TEAL),
                        key("Success target",INK,"|"),key("Uniform actions",SUB,"x")],
               loc="center left",bbox_to_anchor=(.165,.845),ncols=4)
    top = max(r["train"]["train_s"] for r in rows)
    left = min(q["uniform_return"] for r in rows for q in r["checkpoints"])
    for j,a in enumerate(ax):
        a.set_ylim(len(rows)-.5,-.5)
        a.set_yticks(range(len(rows)))
        a.set_yticklabels(LABELS if j==0 else [])
        a.tick_params(axis="y",labelcolor=INK,pad=10,labelsize=10.5)
        a.grid(axis="x")
        for i in range(1,len(rows),2):
            a.axhspan(i-.5,i+.5,color=PALE,ec="none",zorder=-2)
    ax[0].set(xlim=(-.03,1.04),xticks=[0,.25,.5,.75,1],xticklabels=["0","25","50","75","100%"])
    ax[1].set(xlim=(min(-.05,left-.05),1.05),xticks=[-1,-.5,0,.5,1] if left<-.5 else [0,.25,.5,.75,1])
    ax[2].set_xlim(0,top*1.24)
    for a,title in zip(ax,("Mean success","Mean return","Training time for 512M decisions (s)")):
        a.set_title(title,loc="left",pad=10)
    for i,r in enumerate(rows):
        first,last = r["checkpoints"]
        for j,metric in enumerate(("success","return")):
            values = [q["metrics"]["eval_"+metric]["mean"] for q in [first,last]]
            ax[j].plot(values,[i,i],color="#9FB6CA",lw=1.4,zorder=2)
            for k,q in enumerate((first,last)):
                bounds = q["ci"]["mean_"+metric]
                color = (GOLD,TEAL)[k]
                y = i+(.085 if k==0 else -.085)
                ax[j].plot(bounds,[y,y],color=color,lw=1.5,zorder=3)
                ax[j].scatter(values[k],y,s=27,marker=("s","o")[k],color=color,zorder=4)
        ax[0].plot(r["gate"],i,color=INK,marker="|",markersize=13,mew=1.4,zorder=5)
        ax[1].plot(last["uniform_return"],i,color=SUB,marker="x",markersize=5,zorder=5)
        t = r["train"]["train_s"]
        ax[2].barh(i,t,height=.51,color=NAVY)
        ax[2].text(t+top*.024,i,f"{t:.2f}",ha="left",va="center",color=INK,fontsize=9)
    export(fig,dest,"quality","Lines at each marker show 95% bootstrap intervals over learners. "
           "Training time excludes setup and evaluation. Checkpoints matched the 512 standalone runs.",png)


def curves(rows,dest,png,wall):
    fig,axes = plt.subplots(4,4,figsize=(14.5,11.8))
    fig.subplots_adjust(left=.067,bottom=.106,top=.8,right=.964,wspace=.25,hspace=.55)
    axis = "time through evaluation" if wall else "training decisions per learner"
    header(fig,"Learning curves by "+axis,
           "512 independent learners per task   /   seven fixed checkpoints   /   same held-out episodes at every inspection")
    fig.legend(handles=[key("Mean success",TEAL,"o","-"),key("Mean return",NAVY,"s","-"),
                        key("Success target",SUB,"","--")],
               loc="center left",bbox_to_anchor=(.037,.841),ncols=3)
    for i,(r,a) in enumerate(zip(rows,axes.flat)):
        a.set_title(LABELS[i],loc="left",pad=6)
        a.grid(axis="y")
        curve = r["curve"]
        if wall:
            x = np.array([p["launch_to_verified_s"] for p in curve])
            a.set_xlim(0,x.max()*1.03)
            a.set_xticks(np.linspace(0,x.max(),4),[f"{s:g}" if s==0 else f"{s:.1f}" for s in np.linspace(0,x.max(),4)])
        else:
            x = np.array([p["steps"]/1000 for p in curve])
            a.set(xscale="log",xlim=(21000/1000,1150))
            a.set_xticks([25,100,250,1000],["25k","100k","250k","1M"])
            a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        neg = min(p["mean_return"] for p in curve) < -.01
        a.set_ylim(-1.06 if neg else -.055,1.07)
        a.set_yticks([-1,0,1] if neg else [0,.5,1])
        a.axhline(r["gate"],color=SUB,ls="--",lw=1)
        for k,color,marker in [("mean_return",NAVY,"s"),("mean_success",TEAL,"o")]:
            a.plot(x,[p[k] for p in curve],color=color,lw=1.65,marker=marker,ms=4)
    note = ("Horizontal axis in seconds from process launch through the reported score at each checkpoint. "
            "Time scales differ by task." if wall else
            "The horizontal axis uses a logarithmic decision scale. 100K is an intermediate checkpoint on the 1M schedule.")
    export(fig,dest,"wall" if wall else "decisions",note,png)


def scaling(records,dest,png):
    extended = all(d["study"]=="capacity" for d in records)
    name = "capacity" if extended else "scale"
    studies = {d["task"]:d for d in records if d["study"]==name}
    if set(MAIN)-set(studies):
        raise ValueError("Expected all six primary scaling curves")
    fig,axes = plt.subplots(2,2,figsize=(14,10))
    fig.subplots_adjust(left=.085,bottom=.118,top=.766,right=.964,wspace=.22,hspace=.4)
    header(fig,"Scaling independent training on Apple M4",
           "One million decisions per policy   /   16 environments each   /   median of three processes   /   shaded ranges across repeats")
    fig.legend(handles=[key(LABELS[t],c,"o","-") for t,c in zip(MAIN,COLORS)],
               loc="center left",bbox_to_anchor=(.037,.831),ncols=6,columnspacing=1.7)
    for a,(mode,title) in zip(axes.flat,[("train","PPO training  ·  million decisions/s"),
                                         ("memory","Peak physical footprint in MB  ·  highest of three"),
                                         ("env","Environment only  ·  million decisions/s"),
                                         ("inference","Inference only  ·  million forward samples/s")]):
        a.grid(axis="y")
        a.set_xscale("log",base=2)
        a.set_xlim(.91,2240 if extended else 1120)
        ticks = [1,4,16,64,256,512,1024]+([2048] if extended else [])
        a.set_xticks(ticks,list(map(str,ticks)))
        a.tick_params(axis="x",labelrotation=25)
        a.set_title(title,pad=9,loc="left")
        a.axvline(512,color=SUB,lw=.9,linestyle=":")
        for task,color in zip(MAIN,COLORS):
            select = "train" if mode=="memory" else mode
            data = [row for row in studies[task]["summary"] if row["mode"]==select]
            x = [v["count"] for v in data]
            if x!=[2**i for i in range(12 if extended else 11)]:
                raise ValueError("Missing scaling point")
            y = [p["peak" if mode=="memory" else "sps"]/1e6 for p in data]
            if mode!="memory":
                a.fill_between(x,[p["min_sps"]/1e6 for p in data],[p["max_sps"]/1e6 for p in data],
                               color=color,alpha=.12,lw=0)
            a.plot(x,y,lw=1.7,ms=4,marker="o",color=color)
        a.set_ylim(bottom=0)
    export(fig,dest,"capacity" if extended else "scaling","Horizontal axes show independent learners. The dotted line marks 512. "
           "Only the upper left measures training. Inference uses fixed encoded inputs.",png)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--quality",type=Path)
    p.add_argument("--scaling",type=Path)
    p.add_argument("--png",action="store_true",help="also export high-resolution previews")
    args = p.parse_args()
    if not args.quality and not args.scaling:
        p.error("provide an audited summary")
    args.dest.mkdir(parents=True,exist_ok=True)
    theme()
    if args.quality:
        results = checked(json.loads(args.quality.read_text()))
        quality(results,args.dest,args.png)
        curves(results,args.dest,args.png,False)
        curves(results,args.dest,args.png,True)
    if args.scaling:
        scaling(json.loads(args.scaling.read_text()),args.dest,args.png)
