"""SQLite is the source of truth. Every launch has a single non-reusable slot."""

from __future__ import annotations

import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .common import (
    HERE,
    SCHEDULE,
    Blocked,
    atomic,
    canonical,
    digest,
    read,
    require,
    seal,
    sha,
    strict_loads,
)
from .roles import PILOT, PROTECTED, ROLES

DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY, at REAL NOT NULL, actor TEXT NOT NULL,
    kind TEXT NOT NULL, detail TEXT NOT NULL, previous TEXT NOT NULL, hash TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY, family TEXT NOT NULL, brief TEXT NOT NULL, protected INTEGER NOT NULL,
    phase TEXT NOT NULL, last_seen REAL, last_action TEXT, calls INTEGER DEFAULT 0,
    decisions INTEGER DEFAULT 0, contributions INTEGER DEFAULT 0,
    evidence REAL DEFAULT 0, priority REAL DEFAULT 1, failures INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY, at REAL, agent TEXT REFERENCES agents(id), topic TEXT,
    detail TEXT NOT NULL, shared INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS inference (
    id INTEGER PRIMARY KEY, at REAL NOT NULL, agent TEXT REFERENCES agents(id),
    task TEXT NOT NULL, model TEXT NOT NULL, prompt_hash TEXT NOT NULL, prompt TEXT NOT NULL,
    response TEXT, input_tokens INTEGER, output_tokens INTEGER, elapsed REAL, state TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY, created REAL, owner TEXT REFERENCES agents(id),
    reviewer TEXT REFERENCES agents(id), kind TEXT NOT NULL, area TEXT NOT NULL,
    hypothesis TEXT NOT NULL, risk TEXT NOT NULL, falsifier TEXT NOT NULL, expected REAL,
    fingerprint TEXT UNIQUE, config TEXT, parents TEXT, state TEXT, priority REAL DEFAULT 1,
    revision TEXT, patch TEXT, command TEXT, outcome TEXT, review TEXT, updated REAL,
    CHECK(owner!=reviewer));
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE, agent TEXT, kind TEXT, payload TEXT,
    priority REAL NOT NULL, state TEXT NOT NULL, lease TEXT UNIQUE, expires REAL, heartbeat REAL,
    attempts INTEGER DEFAULT 0, result TEXT);
CREATE TABLE IF NOT EXISTS launches (
    id INTEGER PRIMARY KEY, group_name TEXT NOT NULL, position INTEGER NOT NULL, seed INTEGER NOT NULL,
    arm TEXT NOT NULL, revision TEXT NOT NULL, planned TEXT NOT NULL, folder TEXT UNIQUE,
    state TEXT NOT NULL, started REAL, finished REAL, evidence TEXT, error TEXT,
    UNIQUE(group_name,position), UNIQUE(group_name,seed,arm));
CREATE TABLE IF NOT EXISTS resources (
    id INTEGER PRIMARY KEY, at REAL, detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clocks (
    id INTEGER PRIMARY KEY, start REAL NOT NULL, stop REAL NOT NULL, why TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS used_seeds (seed INTEGER PRIMARY KEY, purpose TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS job_order ON jobs(state,priority,id);
CREATE INDEX IF NOT EXISTS exp_order ON experiments(state,priority,id);
CREATE INDEX IF NOT EXISTS mem_agent ON memory(agent,id);
CREATE TRIGGER IF NOT EXISTS fixed_launch BEFORE UPDATE ON launches WHEN
    old.state IN ('verified','failed','missing') OR old.group_name!=new.group_name OR
    old.position!=new.position OR old.seed!=new.seed OR old.arm!=new.arm OR
    old.planned!=new.planned OR old.revision!=new.revision OR old.folder!=new.folder OR
    (old.state='running' AND new.state NOT IN ('failed','verified')) OR
    (old.state='planned' AND new.state NOT IN ('running','missing'))
    BEGIN SELECT RAISE(ABORT,'launch is immutable'); END;
CREATE TRIGGER IF NOT EXISTS keep_launch BEFORE DELETE ON launches
    BEGIN SELECT RAISE(ABORT,'cannot delete evidence'); END;
CREATE TRIGGER IF NOT EXISTS protect_anchors BEFORE UPDATE ON meta
    WHEN old.key IN ('start','deadline','commitment','freeze','pilot_passed','contract')
    BEGIN SELECT RAISE(ABORT,'immutable anchor'); END;
CREATE TRIGGER IF NOT EXISTS protect_meta BEFORE DELETE ON meta
    BEGIN SELECT RAISE(ABORT,'cannot delete anchors'); END;
"""
for table in ("events", "memory", "clocks"):
    for op in ("UPDATE", "DELETE"):
        DDL += (
            f"CREATE TRIGGER IF NOT EXISTS keep_{table}_{op} BEFORE {op} ON {table} "
            "BEGIN SELECT RAISE(ABORT,'append only'); END;\n"
        )


def schedule(n, low, high, rand=None):
    require(n > 0 and n % 2 == 0, "even paired schedule required")
    rand = rand or secrets.SystemRandom()
    seeds = rand.sample(range(low, high + 1), n)
    first = []
    for i in range(0, n, 10):
        block = ["baseline", "candidate"] * (min(10, n - i) // 2)
        rand.shuffle(block)
        first.extend(block)
    return [dict(seed=s, first=a) for s, a in zip(seeds, first)]


def expand(order):
    for p in order:
        yield p["seed"], p["first"]
        yield p["seed"], "baseline" if p["first"] == "candidate" else "candidate"


class DetachedWorker(BaseException):
    """Exit without acknowledging the active lease after losing the parent."""


class Journal:
    def __init__(self, root, *, create=False, readonly=False):
        self.root = Path(root).expanduser().resolve()
        self.active_lease = None
        self.owner_pid = None
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        file = self.root / "journal.sqlite3"
        if not create and not file.is_file():
            raise Blocked("no journal in " + str(self.root))
        if create:
            require(not self.root.stat().st_mode & 0o077, "journal directory must be private")
        self.db = sqlite3.connect(
            file.as_uri() + ("?mode=ro" if readonly else "?mode=rwc"),
            timeout=20,
            isolation_level=None,
            uri=True,
        )
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA busy_timeout=20000")
        if not readonly:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            if create:
                self.db.executescript(DDL)
                self.initialize()
        self.verify_contract()

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def tx(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self
            self.db.execute("COMMIT")
        except BaseException:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def rows(self, sql, *args):
        return [dict(x) for x in self.db.execute(sql, args)]

    def one(self, sql, *args):
        row = self.db.execute(sql, args).fetchone()
        return dict(row) if row is not None else None

    def get(self, key, default=None):
        row = self.one("SELECT value FROM meta WHERE key=?", key)
        return strict_loads(row["value"]) if row else default

    def set(self, key, value):
        self.db.execute(
            "INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, canonical(value)),
        )

    def event(self, actor, kind, detail):
        require(self.db.in_transaction, "events must accompany an atomic transaction")
        prev = self.one("SELECT hash FROM events ORDER BY seq DESC LIMIT 1")
        data = [time.time(), actor, kind, canonical(detail), prev["hash"] if prev else "0" * 64]
        self.db.execute(
            "INSERT INTO events(at,actor,kind,detail,previous,hash) VALUES(?,?,?,?,?,?)",
            (*data, digest(data)),
        )

    def log(self, kind, detail, actor="supervisor"):
        with self.tx():
            self.event(actor, kind, detail)

    def chain(self):
        last = "0" * 64
        for row in self.db.execute("SELECT * FROM events ORDER BY seq"):
            require(
                row["previous"] == last and digest(list(row)[1:6]) == row["hash"],
                f"broken event chain at {row['seq']}",
            )
            last = row["hash"]
        return last

    def initialize(self):
        with self.tx():
            if self.get("contract"):
                return
            file = self.root / "contract.json"
            if not file.exists():
                seal(file, (HERE / "contract.json").read_bytes())
            self.set("contract", sha(file))
            self.set("requested", "run")
            self.set("phase", "setup")
            self.set("created", time.time())
            self.set("run_id", secrets.token_hex(6))
            self.set("completion_reserved", 0)
            self.event("supervisor", "initialized", dict(contract=sha(file)))

    def verify_contract(self):
        file = self.root / "contract.json"
        require(
            file.is_file()
            and not file.is_symlink()
            and not file.stat().st_mode & 0o222
            and sha(file) == self.get("contract") == sha(HERE / "contract.json"),
            "contract changed",
        )

    def register(self, pilot=True):
        ids = PILOT if pilot else ROLES
        with self.tx():
            if not pilot:
                require(self.get("pilot_passed"), "pilot has not passed")
            for agent in ids:
                group, brief = ROLES[agent]
                self.db.execute(
                    "INSERT OR IGNORE INTO agents(id,family,brief,protected,phase) VALUES(?,?,?,?,?)",
                    (agent, group, brief, int(agent in PROTECTED), "registered"),
                )
            self.event("supervisor", "roster_registered", dict(count=len(ids), live=False))

    def remember(self, agent, topic, detail, shared=False):
        require(self.db.in_transaction, "memory transaction")
        return self.db.execute(
            "INSERT INTO memory(at,agent,topic,detail,shared) VALUES(?,?,?,?,?)",
            (time.time(), agent, topic, canonical(detail), int(shared)),
        ).lastrowid

    def observe(self, reading):
        self.db.execute("INSERT INTO resources(at,detail) VALUES(?,?)", (reading["at"], canonical(reading)))

    def allocate(self, n, purpose):
        with self.tx():
            known = self.get("seeds:" + purpose)
            if known is not None:
                require(len(known) == n, "schedule changed")
                return known
            seeds = []
            while len(seeds) < n:
                seed = secrets.SystemRandom().randint(*SCHEDULE["development_seed_range"])
                if self.db.execute(
                    "INSERT OR IGNORE INTO used_seeds VALUES(?,?)", (seed, purpose)
                ).rowcount:
                    seeds.append(seed)
            self.set("seeds:" + purpose, seeds)
            return seeds

    def seal_schedule(self):
        file = self.root / "sealed" / "final.json"
        with self.tx():
            if self.get("commitment"):
                require(
                    not file.is_symlink()
                    and not file.stat().st_mode & 0o222
                    and sha(file) == self.get("commitment"),
                    "holdout tampered",
                )
                return
            if not file.exists():
                order = schedule(SCHEDULE["pairs"], *SCHEDULE["final_seed_range"])
                seal(file, dict(nonce=secrets.token_hex(32), order=order))
            self.set("commitment", sha(file))
            self.event("referee", "preregistered", dict(pairs=SCHEDULE["pairs"], sha256=sha(file)))

    def unseal(self):
        require(self.get("freeze") is not None and self.get("deadline"), "finalist has not been frozen")
        file = self.root / "sealed" / "final.json"
        require(
            file.resolve() == file
            and not file.stat().st_mode & 0o222
            and sha(file) == self.get("commitment"),
            "holdout changed",
        )
        order = read(file)["order"]
        require(len(order) == 100 and len({p["seed"] for p in order}) == 100, "holdout count")
        for start in range(0, 100, 10):
            require(
                sum(r["first"] == "baseline" for r in order[start : start + 10]) == 5, "unbalanced holdout"
            )
        lo, hi = SCHEDULE["final_seed_range"]
        require(
            all(
                type(p["seed"]) is int and lo <= p["seed"] <= hi and p["first"] in ("baseline", "candidate")
                for p in order
            ),
            "invalid or overlapping seed schedule",
        )
        require(
            not self.one("SELECT seed FROM used_seeds WHERE seed BETWEEN ? AND ?", lo, hi),
            "development holdout overlap",
        )
        return order

    def plan(self, group, specs):
        """Persist the entire sequence before starting any arm."""
        require(bool(re.fullmatch(r"[A-Za-z0-9_-]+", group)) and specs, "unsafe or empty schedule")
        require(all(re.fullmatch(r"[A-Za-z0-9_-]+", s["arm"]) for s in specs), "unsafe arm label")
        with self.tx():
            old = self.rows("SELECT planned FROM launches WHERE group_name=? ORDER BY position", group)
            if old:
                require([strict_loads(o["planned"]) for o in old] == specs, "plan changed")
                return
            for pos, spec in enumerate(specs):
                folder = self.root / "trials" / group / f"{pos:03}-{spec['arm']}"
                require(
                    folder.resolve() == folder
                    and folder.is_relative_to(self.root / "trials")
                    and not folder.exists(),
                    "stale or redirected destination",
                )
                self.db.execute(
                    """INSERT INTO launches(group_name,position,seed,arm,revision,planned,folder,state)
                    VALUES(?,?,?,?,?,?,?,'planned')""",
                    (group, pos, spec["seed"], spec["arm"], spec["revision"], canonical(spec), str(folder)),
                )
            self.event("referee", "planned", dict(group=group, count=len(specs), sha256=digest(specs)))

    def begin(self, number):
        with self.tx():
            row = self.one("SELECT * FROM launches WHERE id=?", number)
            require(row and row["state"] == "planned", "cannot relaunch")
            require(not self.one("SELECT id FROM launches WHERE state='running'"), "other benchmark active")
            require(
                not self.one(
                    "SELECT id FROM launches WHERE group_name=? AND position<? AND state='planned'",
                    row["group_name"],
                    row["position"],
                ),
                "order violation",
            )
            if self.get("requested") != "run":
                raise Blocked("campaign paused or stopped")
            require(time.time() < self.get("deadline", float("inf")), "deadline")
            self.db.execute(
                "UPDATE launches SET state='running',started=? WHERE id=?", (time.time(), number)
            )
            self.event("referee", "launch", dict(id=number, group=row["group_name"]))

    def finish(self, number, *, evidence=None, error=None):
        require((evidence is None) != (error is None), "one launch verdict required")
        state = "verified" if evidence is not None else "failed"
        with self.tx():
            n = self.db.execute(
                """UPDATE launches SET state=?,finished=?,evidence=?,error=?
                WHERE id=? AND state='running'""",
                (state, time.time(), canonical(evidence) if evidence is not None else None, error, number),
            ).rowcount
            require(n == 1, "launch already settled")
            self.event("referee", state, dict(id=number, hash=digest(evidence), error=error))

    def results(self, group):
        rows = self.rows("SELECT * FROM launches WHERE group_name=? ORDER BY position", group)
        return [
            dict(**(strict_loads(r["evidence"]) if r["evidence"] else {}))
            | {k: r[k] for k in ("arm", "seed", "revision", "state", "error", "folder", "position")}
            for r in rows
        ]

    def enqueue(self, name, agent, kind, payload, priority=1):
        with self.tx():
            if self.db.execute(
                """INSERT OR IGNORE INTO jobs(name,agent,kind,payload,priority,state)
                                VALUES(?,?,?,?,?,'ready')""",
                (name, agent, kind, canonical(payload), priority),
            ).rowcount:
                self.event(agent, "queued", dict(name=name, kind=kind))

    def claim(self, ttl=180):
        with self.tx():
            now = time.time()
            if self.get("requested") != "run" or now >= self.get("deadline", float("inf")):
                return None
            self.requeue(now)
            job = self.one("SELECT * FROM jobs WHERE state='ready' ORDER BY priority DESC,id LIMIT 1")
            if job:
                job["lease"] = uuid.uuid4().hex
                self.db.execute(
                    """UPDATE jobs SET lease=?,heartbeat=?,expires=?,state='leased',
                                   attempts=attempts+1 WHERE id=?""",
                    (job["lease"], now, now + ttl, job["id"]),
                )
                self.event(job["agent"], "claimed", dict(id=job["id"], attempt=job["attempts"] + 1))
            return job

    def renew(self, token, ttl=180):
        now = time.time()
        require(
            self.db.execute(
                """UPDATE jobs SET heartbeat=?,expires=?
                WHERE lease=? AND state='leased' AND expires>?""",
                (now, now + ttl, token, now),
            ).rowcount
            == 1,
            "expired lease",
        )

    def finish_job(self, token, result, *, failed=False, agent=None):
        """Inside a decision's own transaction, so its effect and its lease survive together."""
        require(self.db.in_transaction, "job completion needs a transaction")
        job = self.one(
            "SELECT * FROM jobs WHERE lease=? AND state='leased' AND expires>?", token, time.time()
        )
        require(job, "expired or stale lease")
        if agent is not None:
            require(job["agent"] == agent, "different agent owns lease")
        state = "failed" if failed else "done"
        self.db.execute(
            "UPDATE jobs SET result=?,state=?,expires=NULL WHERE id=?",
            (canonical(result), state, job["id"]),
        )
        self.event(job["agent"], "job_" + state, dict(id=job["id"], result=result))

    def settle(self, token, result, *, failed=False):
        with self.tx():
            self.finish_job(token, result, failed=failed)

    def requeue(self, now):
        for r in self.rows("SELECT * FROM jobs WHERE state='leased' AND expires<=?", now):
            state = "ready" if r["attempts"] < 3 else "failed"
            self.db.execute("UPDATE jobs SET state=?,lease=NULL,expires=NULL WHERE id=?", (state, r["id"]))
            self.event(r["agent"], "lease_expired", dict(id=r["id"], state=state))

    def recover(self):
        """Exclusive recovery. The owner holds the worker or supervisor lock and machine lock."""
        with self.tx():
            now = time.time()
            last = self.get("heartbeat")
            if last and self.get("start") and not self.get("finished"):
                self.gap(last, now, "restart")
            for row in self.rows("SELECT id FROM launches WHERE state='running'"):
                self.db.execute(
                    """UPDATE launches SET state='failed',error='interrupted after reservation',
                                finished=? WHERE id=?""",
                    (now, row["id"]),
                )
                self.event("referee", "interrupted_launch", row)
            self.db.execute("UPDATE agents SET phase='interrupted' WHERE phase IN ('thinking','reading')")
            self.db.execute(
                "UPDATE inference SET state='interrupted' WHERE state IN ('running','completed')"
            )
            self.db.execute("UPDATE jobs SET expires=? WHERE state='leased'", (now,))
            self.requeue(now)
            self.set("heartbeat", now)
            self.event("supervisor", "recovered", dict(deadline=self.get("deadline")))

    def gap(self, start, stop, why):
        if not self.get("start"):
            return
        a, b = max(start, self.get("start")), min(stop, self.get("deadline"))
        if b > a:
            self.db.execute("INSERT INTO clocks(start,stop,why) VALUES(?,?,?)", (a, b, why))

    def beat(self):
        if self.owner_pid is not None and os.getppid() != self.owner_pid:
            # Finish any timed measurement before allowing the outer process to
            # recover the worker. This exception must not settle a model job.
            raise DetachedWorker("watchdog is gone")
        now = time.time()
        self.set("heartbeat", now)
        # Long idle gates and operator pauses can outlast a lease. Only the holder's
        # own worker can renew it. A process restart requeues interrupted leases.
        if self.active_lease is not None:
            self.renew(self.active_lease, ttl=600)

    def request(self, action):
        require(action in {"pause", "resume", "stop"}, "unknown control")
        with self.tx():
            require(not self.get("finished") and self.get("requested") != "stop", "stop is terminal")
            self.set("requested", {"pause": "pause", "resume": "run", "stop": "stop"}[action])
            self.event("operator", action, {})

    def checkpoint(self):
        self.db.execute("PRAGMA wal_checkpoint(PASSIVE)")
        row = self.one("SELECT seq,hash FROM events ORDER BY seq DESC LIMIT 1")
        atomic(
            self.root / "checkpoint.json",
            dict(
                event=row,
                phase=self.get("phase"),
                start=self.get("start"),
                deadline=self.get("deadline"),
                heartbeat=self.get("heartbeat"),
                requested=self.get("requested"),
                freeze=self.get("freeze"),
            ),
        )
