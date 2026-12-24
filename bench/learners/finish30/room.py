"""Construct the 2x2 MultiRoom kernel experiment and check the observation bound."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tarfile

B = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/"experiments"))
import compare
from campaign import ROOT, emit, output, read
from equivalence import execute
from validate import insist

NAMES = ("ref","constant","window","both")
HOST = "src/learners/runtime.hpp"
SHADER = "shaders/learners/observe.metal"
DUMPS = ("x","grad","actors","scores","records")
PREDICATE = """            bool room = c.task == mg::MultiRoom && c.obs == Full && c.encoding != Compact &&
                        (c.mode == Train || c.mode == Evaluate);
"""
WINDOW = """#ifdef LP_ROOM_INDEX
    // In N2-S4 each room has a 2x2 interior. Both interiors are
    // within two cells of the shared door on each axis. Preserve
    // the full scan's row-major order, including the agent cell.
    int left = max(0,g.x-4), right = min(s.w,g.x+5);
    int top = max(0,g.y-4), bottom = min(s.h,g.y+5);
    for (int y = top; y < bottom; ++y) {
        for (int x = left; x < right; ++x) {
            int j = y*s.w+x;
            if (mg::kind(g.cells[j]) < mg::Door) continue;
            if (n < 2) index.pos[n] = ushort(j);
            ++n;
        }
    }
    if (n == 2) {
        index.n = n;
        return;
    }
    n = 0;
#endif
"""


def geometry():
    """Enumerate orientations, offsets, origins, goal choices and agent cells."""
    def inside(x,y):
        return x>=0 and y>=0 and x+4<=25 and y+4<25

    def interior(x,y):
        return {(x+i,y+j) for i in (1,2) for j in (1,2)}

    def radius(a,b):
        return max(abs(a[i]-b[i]) for i in (0,1))

    layouts = positions = distance = 0
    for x,y in itertools.product(range(23),repeat=2):
        if not inside(x,y):
            continue
        for wall,pos,off in itertools.product(range(3),(1,2),(-2,-1)):
            u,v = ((x+3,y+pos),(x+pos,y+3),(x+pos,y))[wall]
            a,b = ((u,v+off),(u+off,v),(u+off,v-3))[wall]
            if not inside(a,b):
                continue
            door = (u,v)
            area = interior(x,y) | interior(a,b) | {door}
            insist(len(area)==9 and all(radius(c,door)<=2 for c in area),"room bound")
            layouts += 1
            for goal in interior(a,b):
                objects = sorted([25*y0+x0 for x0,y0 in (door,goal)])
                for px,py in area:
                    distance = max(distance,radius((px,py),goal))
                    # Every object is in the clipped window and its row-major
                    # address is increasing in the clipped scan as well.
                    local = []
                    for j in objects:
                        oy,ox = divmod(j,25)
                        insist(max(px-4,0)<=ox<min(px+5,25) and max(py-4,0)<=oy<min(py+5,25),
                               "object outside window",door,goal,px,py)
                        local.append((oy-max(0,py-4))*9+ox-max(0,px-4))
                    insist(local[0]<local[1],"object order",local)
                    positions += 1
    insist(layouts>0 and positions==layouts*36 and distance==4,"empty geometry")
    return dict(layouts=layouts,positions=positions,max_axis_distance=distance)


REFERENCE = "0f05d5107bfe01aefe15aa0f686343653c3f236a"


def source_revision(revision):
    # The original plan used a local commit. The audit checks every transformed
    # source file against the build hashes after resolving its public equivalent.
    return REFERENCE if revision=="5f9d6d1e52cffe969dd39afbc0510e53a0777309" else revision


def engine(revision):
    data = subprocess.check_output(["git","archive",source_revision(revision),"Makefile","src","envs","shaders"],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as tree:
        return {m.name:tree.extractfile(m).read() for m in tree if m.isfile()}


def transform(template,name):
    insist(name in NAMES,"unknown variant",name)
    sources = template.copy()
    if name=="ref":
        return sources
    host = sources[HOST].decode()
    shader = sources[SHADER].decode()
    prior = "            if (c.task == mg::DynamicObstacles || c.foldedGroups()) {"
    mark = "inline void reindex(mg::Spec s, device const mg::World& g, threadgroup ObjectIndex& index) {\n    int n = 0;\n"
    insist(host.count(prior)==1 and shader.count(mark)==1,"reference revision")
    replacement = PREDICATE
    if name in ("window","both"):
        replacement += '            if (room) [src appendString:@"#define LP_ROOM_INDEX 1\\n"];\n'
        shader = shader.replace(mark,mark+WINDOW)
    condition = prior.replace("c.foldedGroups()","c.foldedGroups() || room") if name in ("constant","both") else prior
    sources[HOST] = host.replace(prior,replacement+condition).encode()
    sources[SHADER] = shader.encode()
    return sources


def sources(inputs):
    paths = {"shaders/learners","envs/minigrid","src/learners"}
    return {k:hashlib.sha256(data).hexdigest() for k,data in inputs.items()
            if k=="Makefile" or (str(Path(k).parent) in paths and
                                 Path(k).suffix in (".h",".hpp",".mm",".metal"))}


def build(dest,rev):
    revision = subprocess.check_output(["git","rev-parse","--verify",rev+"^{commit}"],cwd=ROOT,text=True).strip()
    geometry_check = geometry()
    print(geometry_check,flush=True)
    base = engine(revision)
    plan = dict(geometry=geometry_check,revision=revision,variants={})
    dest.mkdir(parents=True)
    for name in NAMES:
        folder = dest/name
        program = transform(base,name)
        for key,body in program.items():
            target = folder/key
            insist(folder in target.resolve().parents,"bad path",key)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(body)
        subprocess.run(["make","-sj4","metalpuffer"],cwd=folder,check=True)
        hashes = compare.stamp(folder)
        insist(sources(program)=={k:v for k,v in hashes.items() if k!="metalpuffer"},"source mismatch")
        plan["variants"][name] = hashes
        print("Built",name,flush=True)
    (dest/"evidence").mkdir()
    (dest/"evidence"/"plan.json").write_text(json.dumps(plan,indent=2,sort_keys=True)+"\n")


def matrix():
    for i,(arch,precision,encoder) in enumerate(itertools.product(("mlp","mingru"),("fp16","fp32"),
                                                                 ("relative","objects"))):
        args = ["--env","minigrid-multiroom","--learners",12,"--seed",3_881_001+i*100,
                "--envs-per-learner",16,"--layers",1,"--hidden",32,"--horizon",32,
                "--epochs",2,"--steps-per-learner",8192,"--eval-at","4096,8192","--eval-episodes",16,
                "--arch",arch,"--"+precision,"--encoder",encoder]
        yield i,args


def compare_buffers(dest):
    with output(dest/"evidence"/"tensors.jsonl.gz") as f:
        emit(f,dict(files={k:compare.stamp(dest/k) for k in NAMES}))
        for i,cmd in matrix():
            for name in NAMES:
                r = execute(f"{i}-{name}",cmd,dest/name,buffers=DUMPS)
                emit(f,dict(case=i,arm=name,args=cmd,result=r))
                insist(r["ok"],name,i,r.get("trace"),r.get("error"))
        emit(f,dict(files={k:compare.stamp(dest/k) for k in NAMES}))


def buffer_matches(folder):
    plan = json.loads((folder/"plan.json").read_text())
    insist(plan["geometry"]==geometry(),"geometry")
    reference = engine(plan["revision"])
    for name in NAMES:
        expected = sources(transform(reference,name))
        insist(expected=={k:v for k,v in plan["variants"][name].items() if k!="metalpuffer"},
               "source hash",name)
    data = iter(read(folder/"tensors.jsonl.gz"))
    start = next(data)
    insist(start==dict(files=plan["variants"]),"different builds")
    passed = {k:True for k in NAMES[1:]}
    for i,cmd in matrix():
        reference = None
        for name in NAMES:
            value = next(data)
            insist(value["case"]==i and value["arm"]==name and value["args"]==cmd,"case",name,i)
            r = value["result"]
            seeds = list(range(3_881_001+i*100,3_881_001+i*100+12))
            insist(r["ok"] and r["rc"]==0 and set(r["extra"])==set(DUMPS),"missing result",name,i)
            insist([p["seed"] for p in r["policies"]]==seeds*2 and
                   set(r["checkpoints"])=={f"seed-{s}.ckpt" for s in seeds},"model count",name,i)
            digest = (r["init"],compare.signature(r["policies"]),r["checkpoints"],r["extra"])
            if reference is None:
                reference = digest
            else:
                passed[name] &= digest==reference
    insist(next(data)==start and next(data,None) is None,"buffer file boundaries")
    return plan,passed


def select(folder):
    plan,bits = buffer_matches(folder)
    results = {}
    for n in (1,512):
        log = folder/f"screen-{n}.jsonl.gz"
        design = next(read(log))
        insist(design["files"]==plan["variants"] and design["spec"]==dict(
            cases=["multiroom"],variants=list(NAMES),steps=131072,repeats=8,n=n),"timing setup")
        results[n] = {r["candidate"]:r for r in compare.summary(log,verbose=False)}
    best = "ref"
    best_gain = 0.
    for name in NAMES[1:]:
        small,large = [results[n][name] for n in (1,512)]
        if bits[name] and large["eligible"] and not small["differences"] and small["median_gain"]>=-.02:
            if large["median_gain"]>best_gain:
                best = name
                best_gain = large["median_gain"]
    return dict(plan=plan,choice=best,buffers=bits,measurements=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["build","buffers","select"])
    p.add_argument("folder",type=Path)
    p.add_argument("--revision",default=REFERENCE)
    args = p.parse_args()
    root = args.folder.resolve()
    if args.action=="build":
        build(root,args.revision)
    elif args.action=="buffers":
        compare_buffers(root)
        _,checked = buffer_matches(root/"evidence")
        print("Bit comparisons",checked)
    else:
        screen = select(root)
        for n,results in screen["measurements"].items():
            for name,x in results.items():
                print(n,name,"buffers",screen["buffers"][name],"SPS",x["median_gain"],
                      "wins",x["faster"],"drift",x["differences"])
        print("Selected",screen["choice"])
