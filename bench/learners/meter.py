"""Optional local AppleSMC samples aligned with native monotonic intervals."""
import sys

from campaign import ROOT, emit

sys.path.insert(0,str(ROOT/"bench/head_to_head"))
try:
    from power import BUILD, Sampler, integrate
finally:
    # Keep other scripts (notably tables.py) local to this benchmark.
    sys.path.pop(0)


class PowerLog:
    def __init__(self, output, enabled):
        self.file = output
        self.enabled = enabled
        self.sampler = None

    def __enter__(self):
        if self.enabled and (BUILD/"power").is_file():
            self.sampler = Sampler("metal").__enter__()
        return self

    def __exit__(self, *exc):
        if self.sampler:
            self.sampler.__exit__(*exc)
        rows = self.sampler.rows if self.sampler else []
        emit(self.file,dict(event="power",scope="AppleSMC PSTR system sensor",
                            requested=self.enabled,available=bool(rows),
                            columns=["monotonic_ns","watts","thermal_state"],rows=rows))


def measure(samples, record):
    """Do not fill in gaps, unobserved endpoints or missing sensors."""
    if not samples or not record.get("ok"):
        return {}
    a,b = record["launch_ns"], record["exit_ns"]
    work = [(i["from_ns"],i["done_ns"]) for i in record["rows"]
            if i["type"]=="interval" and i["done_ns"]>i["from_ns"]]
    process = integrate(samples,[(a,b)])
    active = integrate(samples,work)
    flags = [v[2] for v in samples if a <= v[0] <= b]
    return dict(active=active,process=process,samples=len(flags),
                worst_thermal=max(flags) if flags else None)
