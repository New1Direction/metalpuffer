"""The permanent record: a hash-chained journal, a content-addressed store and a SQLite index.

The journal (state/journal.jsonl) is the only source of truth. Every line carries the hash of
the line before it, and nothing is ever edited. state/lab.db is rebuilt from it by project(),
so the database can be deleted, and a crash can lose at most the line being written.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWARM = HERE.parent
ROOT = SWARM.parents[1]
sys.path[:0] = [p for p in (str(SWARM),) if p not in sys.path]
import campaign  # noqa: E402  MetalSwarm's event log, worktree and hashing helpers

ZERO = "0" * 64


def digest(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Journal(campaign.Log):
    """campaign.Log, made safe for several processes. Appends take a file lock and first
    read whatever another process wrote since."""

    @contextmanager
    def _locked(self):
        with self.path.with_name("journal.lock").open("w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._locked():  # the base class repairs a torn last line, so it must be alone
            super().__init__(path)
            self.size = path.stat().st_size if path.exists() else 0  # before anyone else can append

    def refresh(self) -> None:
        """Read lines appended by other processes, checking the chain."""
        if not self.path.exists() or self.path.stat().st_size == self.size:
            return
        with self.path.open("rb") as f:
            f.seek(self.size)
            for raw in f:
                if not raw.endswith(b"\n"):
                    break
                event = json.loads(raw)
                if event["prev"] != self.tip or event["n"] != len(self.events):
                    raise SystemExit(f"{self.path}: event {event['n']} does not follow from the one before it")
                self.events.append(event)
                self.tip = digest(raw.rstrip(b"\n"))
                self.size += len(raw)

    def add(self, kind: str, /, **data) -> dict:
        with self._locked():
            self.refresh()
            event = super().add(kind, **data)
            self.size = self.path.stat().st_size
        return event


class Store:
    """Files named by the SHA-256 of their content, gzipped. Writing the same bytes twice keeps one copy."""

    def __init__(self, folder: Path):
        self.folder = folder

    def path(self, key: str) -> Path:
        return self.folder / key[:2] / f"{key}.gz"

    def put(self, data: bytes) -> str:
        key = digest(data)
        path = self.path(key)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(dir=path.parent)
            with os.fdopen(fd, "wb") as f:
                f.write(gzip.compress(data, mtime=0))
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, path)
        return key

    def put_json(self, value) -> str:
        return self.put(canonical(value).encode())

    def get(self, key: str) -> bytes:
        data = gzip.decompress(self.path(key).read_bytes())
        if digest(data) != key:
            raise ValueError(f"store: {key[:12]} does not match its name")
        return data

    def get_json(self, key: str):
        return json.loads(self.get(key))

    def size(self) -> int:
        return sum(p.stat().st_size for p in self.folder.rglob("*.gz"))


SCHEMA = """
create table meta(key text primary key, value text);
create table events(n integer primary key, t real, kind text, body text);
create table hypotheses(id text primary key, version text, agent text, division text, title text, mode text, runner text,
  confidence real, spec text, registered real);
create table standing(hypothesis text, site text, status text, why text, n integer, primary key(hypothesis, site));
create table experiments(id text primary key, hypothesis text, stage text, site text, target integer, evaluator text, alpha real,
  commitment text, revealed text, verdict text, reason text, numbers text, frozen real, decided real);
create table runs(n integer primary key, experiment text, launch integer, artifact text, ok integer, contaminated integer, seconds real);
create table verifications(n integer primary key, experiment text, hypothesis text, agent text, verdict text, reason text, numbers text);
create table notes(n integer primary key, agent text, kind text, body text, hypothesis text, closed integer);
create table spend(n integer primary key, agent text, resource text, amount real, why text);
create table leases(n integer primary key, resource text, holder text, pid integer, mode text, released integer);
create table sessions(n integer primary key, kind text, body text);
create index runs_by_experiment on runs(experiment);
"""


def project(db: sqlite3.Connection, e: dict) -> None:
    """Fold one event into the index. Unknown kinds are kept in `events` and nowhere else."""
    kind, n, t = e["event"], e["n"], e["t"]
    body = {k: v for k, v in e.items() if k not in ("n", "t", "event", "prev")}
    db.execute("insert into events values(?,?,?,?)", (n, t, kind, canonical(body)))
    if kind == "registered":
        s = e["spec"]
        db.execute("insert or replace into hypotheses values(?,?,?,?,?,?,?,?,?,?)",
                   (s["id"], e["version"], s["agent"], e["division"], s["title"], s["mode"], s["experiment"]["runner"], s["confidence"], canonical(s), t))
    elif kind == "status":
        db.execute("insert or replace into standing values(?,?,?,?,?)", (e["hypothesis"], e["site"], e["status"], e.get("why", ""), n))
    elif kind == "frozen":
        p = e["plan"]
        db.execute("insert into experiments values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (p["id"], p["hypothesis"], p["stage"], p["site"], int(p["target"]),
                    p["evaluator"], p["alpha"], p["commitment"], None, None, None, None, t, None))
    elif kind == "run":
        db.execute("insert into runs values(?,?,?,?,?,?,?)", (n, e["experiment"], e["launch"], e["artifact"], int(e["ok"]),
                                                             int(e["contaminated"]), e["seconds"]))
    elif kind == "verdict":
        db.execute("update experiments set verdict=?, reason=?, numbers=?, revealed=?, decided=? where id=?",
                   (e["verdict"], e["reason"], canonical(e["numbers"]), e.get("secret"), t, e["experiment"]))
    elif kind == "verification":
        db.execute("insert into verifications values(?,?,?,?,?,?,?)", (n, e["experiment"], e["hypothesis"], e["agent"], e["verdict"],
                                                                      e["reason"], canonical(e["numbers"])))
    elif kind == "note":
        db.execute("insert into notes values(?,?,?,?,?,0)", (n, e["agent"], e["kind"], e["text"], e.get("hypothesis")))
        if e.get("closes") is not None:
            db.execute("update notes set closed=1 where n=?", (e["closes"],))
    elif kind == "spend":
        db.execute("insert into spend values(?,?,?,?,?)", (n, e.get("agent"), e["resource"], e["amount"], e["why"]))
    elif kind == "lease":
        db.execute("insert into leases values(?,?,?,?,?,0)", (n, e["resource"], e["holder"], e["pid"], e["mode"]))
    elif kind == "lease_end":
        db.execute("update leases set released=1 where n=?", (e["lease"],))
    elif kind in ("session", "session_end", "rest", "evaluator", "selftest", "control"):
        db.execute("insert into sessions values(?,?,?)", (n, kind, canonical(body)))


class Lab:
    """Everything persistent, opened together."""

    def __init__(self, state: Path):
        self.state = state.resolve()
        self.journal = Journal(self.state / "journal.jsonl")
        self.store = Store(self.state / "store")
        with self.journal._locked():  # two processes must not create the index at once
            self.db = self._index()

    def _index(self) -> sqlite3.Connection:
        path = self.state / "lab.db"
        for attempt in (0, 1):
            db = sqlite3.connect(path, timeout=30)
            db.row_factory = sqlite3.Row
            try:
                if not db.execute("select name from sqlite_master where name='meta'").fetchone():
                    db.executescript(SCHEMA)
                self.sync(db)
                return db
            except (sqlite3.DatabaseError, ValueError):
                db.close()  # damaged, from an older schema, or from another journal: the journal has everything
                if attempt:
                    raise
                path.unlink(missing_ok=True)
        raise AssertionError("unreachable")

    def sync(self, db: sqlite3.Connection | None = None) -> None:
        db = db or self.db
        self.journal.refresh()
        with db:
            db.execute("begin immediate")
            row = db.execute("select value from meta where key='tip'").fetchone()
            done = db.execute("select count(*) from events").fetchone()[0]
            events = self.journal.events
            tip = events[done]["prev"] if done < len(events) else self.journal.tip if done == len(events) else None
            if done and (row is None or row[0] != tip):
                raise ValueError("the index belongs to another journal")
            for e in events[done:]:
                project(db, e)
            db.execute("insert or replace into meta values('tip',?)", (self.journal.tip,))

    def add(self, kind: str, /, **data) -> dict:
        """Journal one event. It is first folded into the index and rolled back, because an event that the
        index cannot hold would make every later start fail."""
        self.sync()
        trial = json.loads(json.dumps(data, allow_nan=False))
        json.dumps(trial, ensure_ascii=False).encode()  # refuses broken Unicode
        self.db.execute("begin")
        try:
            project(self.db, {"n": 2**62, "t": 0.0, "event": kind, **trial})
        except (sqlite3.Error, OverflowError, KeyError, TypeError) as x:
            raise ValueError(f"this {kind} event does not fit the record: {type(x).__name__}: {x}") from None
        finally:
            self.db.execute("rollback")
        event = self.journal.add(kind, **data)
        self.sync()
        return event

    def rows(self, sql: str, *args) -> list[dict]:
        self.sync()
        return [dict(r) for r in self.db.execute(sql, args)]

    def one(self, sql: str, *args) -> dict | None:
        return next(iter(self.rows(sql, *args)), None)

    def standing(self, hypothesis: str, site: str) -> str:
        """Where a hypothesis stands on one kind of machine. A verdict elsewhere says nothing about this one.
        A withdrawal does: the owner takes back the claim, not the machine, so it holds wherever nothing was decided."""
        row = self.one("select status from standing where hypothesis=? and site=?", hypothesis, site)
        if row and row["status"] not in ("registered", "blocked"):
            return row["status"]
        if self.one("select 1 from standing where hypothesis=? and status='withdrawn'", hypothesis):
            return "withdrawn"
        return row["status"] if row else "registered"

    def check(self) -> list[str]:
        """Problems with the record itself: the chain, the store, and history rewritten since the last commit."""
        bad = []
        try:
            fresh = campaign.Log(self.journal.path)
        except SystemExit as x:
            return [str(x)]
        for e in fresh.events:
            for key in artifacts(e):
                try:
                    self.store.get(key)
                except (OSError, ValueError) as x:
                    bad.append(f"event {e['n']}: artifact {key[:12]} is missing or changed ({type(x).__name__})")
        try:
            name = self.journal.path.relative_to(ROOT)
            old = subprocess.run(["git", "show", f"HEAD:{name}"], cwd=ROOT, capture_output=True)
            if old.returncode == 0 and not self.journal.path.read_bytes().startswith(old.stdout):
                bad.append("the journal does not begin with the committed one, so history was rewritten")
        except ValueError:
            pass  # a state folder outside this repository
        return bad


def artifacts(event: dict) -> list[str]:
    """Store keys an event refers to."""
    keys = [event[k] for k in ("artifact",) if event.get(k)]
    if event["event"] == "frozen":
        keys += event["plan"]["sources"].values()
    if event["event"] in ("verification", "selftest", "control"):
        keys += event.get("artifacts", [])
    return keys
