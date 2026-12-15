#!/usr/bin/env python3
"""
metalpuffer Zero-Copy POSIX Shared-Memory External Simulator Client (Python 3 Stdlib ONLY!)

Connects any external Python simulator (Gymnasium, MuJoCo, PyBullet, Isaac, custom physics)
directly to `metalpuffer --env-lib examples/shm_bridge.dylib` over:
  - Data plane:    Zero-copy POSIX shared memory (`multiprocessing.shared_memory`)
  - Control plane: 1-byte POSIX FIFO doorbells (`/tmp/mp_<name>.req` & `.ack`)
ZERO third-party pip packages, ZERO ctypes ABI quirks, ZERO JSON/pickle serialization!

Quickstart (live end-to-end training with built-in demo env `py_grid_chase`):
    python3 runtime/mp_shm_client.py --name mp_shm --num-envs 64 &
    MP_SHM_NAME=mp_shm ./metalpuffer --env-lib examples/shm_bridge.dylib \\
        --arch mlp --layers 1 --hidden 64 --num-envs 64 --bptt 16 --total-steps 250000 --no-tui

Wrapping your own simulator:
    Pass any object implementing `reset_all(srv, count, seed, difficulty)` and
    `step_slice(srv, start, count, difficulty)` to `MetalPufferShmServer.serve(...)`,
    writing directly into the zero-copy `memoryview` buffers (`mv_obs`, `mv_rew`,
    `mv_term`, `mv_trunc`)!
"""

import argparse
import errno
import math
from multiprocessing import shared_memory
import os
import random
import signal
import struct

MP_SHM_MAGIC = 0x4D505348  # "MPSH"
MP_SHM_VERSION = 1
MP_SHM_MAX_EP_BATCH = 256

MP_SHM_CMD_NONE = 0
MP_SHM_CMD_INIT = 1
MP_SHM_CMD_STEP = 2
MP_SHM_CMD_SHUTDOWN = 3

ACT_DISCRETE = 0
ACT_MULTIDISCRETE = 1
ACT_CONTINUOUS = 2
ACT_CONTINUOUS_TANH = 3

# Must match `MpShmHeader` (408 bytes) in examples/shm_bridge.c byte-for-byte!
HEADER_STRUCT = struct.Struct("<24I64s128s4IQfI11Q")
assert HEADER_STRUCT.size == 408

CMD_OFFSET = 288
CMD_STRUCT = struct.Struct("<4IQfI")


def _align64(x: int) -> int:
    return (x + 63) & ~63


class MetalPufferShmServer:
    """Zero-copy POSIX shared-memory bridge server for metalpuffer --env-lib examples/shm_bridge.dylib."""

    def __init__(
        self,
        shm_name: str,
        env_name: str,
        num_agents: int,
        obs_dim: int,
        action_type: int = ACT_DISCRETE,
        branch_sizes=(4,),
        agents_per_env: int = 1,
        critic_obs_dim: int = 0,
        has_action_mask: bool = False,
        metric_names=(),
    ) -> None:
        bare = shm_name[1:] if shm_name.startswith("/") else shm_name
        if not bare or len(bare) > 26 or "/" in bare:
            raise ValueError(f"shm_name {shm_name!r} must be 1..26 chars without extra '/'")

        self.bare_name = bare
        self.req_path = f"/tmp/mp_{bare}.req"
        self.ack_path = f"/tmp/mp_{bare}.ack"
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_type = int(action_type)
        self.agents_per_env = max(1, int(agents_per_env))
        self.has_action_mask = 1 if has_action_mask else 0

        bs = list(branch_sizes)
        if self.action_type in (ACT_CONTINUOUS, ACT_CONTINUOUS_TANH):
            self.action_branches = len(bs) if len(bs) > 1 else bs[0]
            self.actor_out_dim = self.action_branches
            padded_bs = [0] * 8
        else:
            self.action_branches = len(bs)
            self.actor_out_dim = sum(bs)
            padded_bs = (bs + [0] * 8)[:8]

        off = _align64(HEADER_STRUCT.size)
        self.off_obs = off
        off = _align64(off + self.num_agents * self.obs_dim * 4)
        self.off_cobs = off
        off = _align64(off + self.num_agents * self.critic_obs_dim * 4)
        self.off_actions = off
        off = _align64(off + self.num_agents * self.action_branches * 4)
        self.off_rewards = off
        off = _align64(off + self.num_agents * 4)
        self.off_terminals = off
        off = _align64(off + self.num_agents)
        self.off_truncations = off
        off = _align64(off + self.num_agents)
        self.off_masks = off
        off = _align64(off + (self.num_agents * self.actor_out_dim if self.has_action_mask else 0))
        self.off_ep_returns = off
        off = _align64(off + MP_SHM_MAX_EP_BATCH * 4)
        self.off_ep_lengths = off
        off = _align64(off + MP_SHM_MAX_EP_BATCH * 4)
        self.off_ep_metrics = off
        off = _align64(off + MP_SHM_MAX_EP_BATCH * 4 * 4)
        self.total_bytes = off

        self.shm = None
        self.req_fd = -1
        self.ack_fd = -1

        # Clean up any stale segment from an earlier killed run
        try:
            old = shared_memory.SharedMemory(name=self.bare_name, create=False)
            old.close()
            old.unlink()
        except FileNotFoundError:
            pass

        self.shm = shared_memory.SharedMemory(name=self.bare_name, create=True, size=self.total_bytes)

        mnames = list(metric_names)[:4]
        metric_blob = b"".join(m.encode("ascii")[:31].ljust(32, b"\x00") for m in mnames).ljust(128, b"\x00")
        env_blob = env_name.encode("ascii")[:63].ljust(64, b"\x00")

        hdr_bytes = HEADER_STRUCT.pack(
            MP_SHM_MAGIC,
            MP_SHM_VERSION,
            self.num_agents,
            self.obs_dim,
            self.critic_obs_dim,
            self.action_type,
            self.action_branches,
            *padded_bs,
            self.agents_per_env,
            self.has_action_mask,
            0,  # obs_c
            0,  # obs_h
            0,  # obs_w
            len(mnames),
            self.actor_out_dim,
            0,  # pad0
            0,  # pad1
            env_blob,
            metric_blob,
            MP_SHM_CMD_NONE,
            0,  # start_agent
            0,  # count
            0,  # step_seq
            0,  # seed
            0.0,  # difficulty
            0,  # ep_completed
            self.off_obs,
            self.off_cobs,
            self.off_actions,
            self.off_rewards,
            self.off_terminals,
            self.off_truncations,
            self.off_masks,
            self.off_ep_returns,
            self.off_ep_lengths,
            self.off_ep_metrics,
            self.total_bytes,
        )
        self.shm.buf[: HEADER_STRUCT.size] = hdr_bytes

        # Zero-copy typed memoryview slices directly over the POSIX shm segment!
        mv = self.shm.buf
        self.mv_obs = mv[self.off_obs : self.off_obs + self.num_agents * self.obs_dim * 4].cast("f")
        act_fmt = "f" if self.action_type in (ACT_CONTINUOUS, ACT_CONTINUOUS_TANH) else "i"
        self.mv_act = mv[self.off_actions : self.off_actions + self.num_agents * self.action_branches * 4].cast(act_fmt)
        self.mv_rew = mv[self.off_rewards : self.off_rewards + self.num_agents * 4].cast("f")
        self.mv_term = mv[self.off_terminals : self.off_terminals + self.num_agents].cast("B")
        self.mv_trunc = mv[self.off_truncations : self.off_truncations + self.num_agents].cast("B")
        self.mv_ep_ret = mv[self.off_ep_returns : self.off_ep_returns + MP_SHM_MAX_EP_BATCH * 4].cast("f")
        self.mv_ep_len = mv[self.off_ep_lengths : self.off_ep_lengths + MP_SHM_MAX_EP_BATCH * 4].cast("f")
        self.mv_ep_met = mv[self.off_ep_metrics : self.off_ep_metrics + MP_SHM_MAX_EP_BATCH * 16].cast("f")
        self._ep_count = 0

        # Create 1-byte POSIX FIFO doorbells (O_RDWR avoids open() deadlock before client connects!)
        for p in (self.req_path, self.ack_path):
            if os.path.exists(p):
                os.unlink(p)
            os.mkfifo(p, 0o600)
        self.req_fd = os.open(self.req_path, os.O_RDWR)
        self.ack_fd = os.open(self.ack_path, os.O_RDWR)

    def record_episode(
        self,
        ep_return: float,
        ep_length: float,
        m0: float = 0.0,
        m1: float = 0.0,
        m2: float = 0.0,
        m3: float = 0.0,
    ) -> None:
        idx = self._ep_count
        if idx < MP_SHM_MAX_EP_BATCH:
            self.mv_ep_ret[idx] = ep_return
            self.mv_ep_len[idx] = ep_length
            base = idx * 4
            self.mv_ep_met[base + 0] = m0
            self.mv_ep_met[base + 1] = m1
            self.mv_ep_met[base + 2] = m2
            self.mv_ep_met[base + 3] = m3
            self._ep_count = idx + 1

    def serve(self, env_impl) -> None:
        stop = False

        def _on_sig(_sig, _frame):
            nonlocal stop
            stop = True

        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

        print(
            f"[mp_shm_client] Serving '{env_impl.name}' on /{self.bare_name} "
            f"(num_agents={self.num_agents}, obs_dim={self.obs_dim}, shm={self.total_bytes/1024:.1f} KB)...",
            flush=True,
        )
        buf = self.shm.buf
        req_fd = self.req_fd
        ack_fd = self.ack_fd
        one = b"\x01"

        while not stop:
            try:
                tok = os.read(req_fd, 1)
                if not tok:
                    continue
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                raise

            cmd, start, count, _seq, seed, difficulty, _epc = CMD_STRUCT.unpack_from(buf, CMD_OFFSET)
            self._ep_count = 0

            if cmd == MP_SHM_CMD_INIT:
                env_impl.reset_all(self, count, seed, difficulty)
                struct.pack_into("<I", buf, CMD_OFFSET + 28, self._ep_count)
                os.write(ack_fd, one)
            elif cmd == MP_SHM_CMD_STEP:
                env_impl.step_slice(self, start, count, difficulty)
                struct.pack_into("<I", buf, CMD_OFFSET + 28, self._ep_count)
                os.write(ack_fd, one)
            elif cmd == MP_SHM_CMD_SHUTDOWN:
                os.write(ack_fd, one)
                break
            else:
                os.write(ack_fd, one)

    def close(self) -> None:
        for attr in ("mv_obs", "mv_act", "mv_rew", "mv_term", "mv_trunc", "mv_ep_ret", "mv_ep_len", "mv_ep_met"):
            mv = getattr(self, attr, None)
            if mv is not None:
                mv.release()
                setattr(self, attr, None)
        if self.req_fd >= 0:
            os.close(self.req_fd)
            self.req_fd = -1
        if self.ack_fd >= 0:
            os.close(self.ack_fd)
            self.ack_fd = -1
        for p in (self.req_path, self.ack_path):
            try:
                os.unlink(p)
            except FileNotFoundError:
                pass
        if self.shm is not None:
            self.shm.close()
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
            self.shm = None


class PyGridChaseEnv:
    """
    Fast pure-Python stdlib vectorized demo environment ("py_grid_chase"):
      - 2D continuous arena [-1, 1]^2, 4 discrete actions (UP, DOWN, LEFT, RIGHT)
      - Agent chases randomly spawned targets (+2.0 per hit, +1.5 delta-dist shaping, 64 steps max)
      - Streams `hits` and `hit_rate` custom telemetry metrics live into metalpuffer!
    """

    name = "py_grid_chase"
    obs_dim = 8
    branch_sizes = (4,)
    metric_names = ("hits", "hit_rate")

    def __init__(self, num_envs: int) -> None:
        self.n = num_envs
        self.x = [0.0] * num_envs
        self.y = [0.0] * num_envs
        self.vx = [0.0] * num_envs
        self.vy = [0.0] * num_envs
        self.tx = [0.0] * num_envs
        self.ty = [0.0] * num_envs
        self.step_cnt = [0] * num_envs
        self.hits = [0] * num_envs
        self.ep_ret = [0.0] * num_envs
        self.rng = random.Random(42)

    def _reset_one(self, i: int) -> None:
        u = self.rng.uniform
        self.x[i] = u(-0.7, 0.7)
        self.y[i] = u(-0.7, 0.7)
        self.vx[i] = 0.0
        self.vy[i] = 0.0
        self.tx[i] = u(-0.85, 0.85)
        self.ty[i] = u(-0.85, 0.85)
        self.step_cnt[i] = 0
        self.hits[i] = 0
        self.ep_ret[i] = 0.0

    def _write_obs(self, srv: MetalPufferShmServer, i: int) -> None:
        obs = srv.mv_obs
        b = i * 8
        xi, yi = self.x[i], self.y[i]
        obs[b + 0] = xi
        obs[b + 1] = yi
        obs[b + 2] = self.vx[i] * 5.0
        obs[b + 3] = self.vy[i] * 5.0
        obs[b + 4] = self.tx[i] - xi
        obs[b + 5] = self.ty[i] - yi
        obs[b + 6] = 1.0 - self.step_cnt[i] * (1.0 / 64.0)
        obs[b + 7] = self.hits[i] * 0.25

    def reset_all(self, srv: MetalPufferShmServer, count: int, seed: int, _difficulty: float) -> None:
        self.rng.seed(seed)
        for i in range(count):
            self._reset_one(i)
            self._write_obs(srv, i)

    def step_slice(self, srv: MetalPufferShmServer, start: int, count: int, _difficulty: float) -> None:
        act = srv.mv_act
        rew_mv = srv.mv_rew
        term_mv = srv.mv_term
        trunc_mv = srv.mv_trunc
        xs, ys, vxs, vys = self.x, self.y, self.vx, self.vy
        txs, tys, steps, hits, rets = self.tx, self.ty, self.step_cnt, self.hits, self.ep_ret
        hypot = math.hypot
        u = self.rng.uniform

        for i in range(start, start + count):
            a = act[i]
            ax = -0.055 if a == 2 else (0.055 if a == 3 else 0.0)
            ay = 0.055 if a == 0 else (-0.055 if a == 1 else 0.0)

            xi, yi = xs[i], ys[i]
            txi, tyi = txs[i], tys[i]
            prev_d = hypot(txi - xi, tyi - yi)

            vxi = vxs[i] * 0.78 + ax
            vyi = vys[i] * 0.78 + ay
            xi += vxi
            yi += vyi
            if xi < -1.0:
                xi = -1.0
                vxi *= -0.3
            elif xi > 1.0:
                xi = 1.0
                vxi *= -0.3
            if yi < -1.0:
                yi = -1.0
                vyi *= -0.3
            elif yi > 1.0:
                yi = 1.0
                vyi *= -0.3

            d = hypot(txi - xi, tyi - yi)
            r = 1.5 * (prev_d - d) - 0.01
            if d < 0.18:
                r += 2.0
                hits[i] += 1
                txi = u(-0.85, 0.85)
                tyi = u(-0.85, 0.85)
                txs[i], tys[i] = txi, tyi

            xs[i], ys[i], vxs[i], vys[i] = xi, yi, vxi, vyi
            st = steps[i] + 1
            steps[i] = st
            ep_r = rets[i] + r
            rets[i] = ep_r

            done = 1 if st >= 64 else 0
            rew_mv[i] = r
            term_mv[i] = 0
            trunc_mv[i] = done

            if done:
                h = hits[i]
                srv.record_episode(ep_r, float(st), float(h), 1.0 if h > 0 else 0.0)
                self._reset_one(i)
            self._write_obs(srv, i)


def main() -> None:
    ap = argparse.ArgumentParser(description="metalpuffer zero-copy POSIX shm external simulator client")
    ap.add_argument("--name", default="mp_shm", help="Shared-memory name (1..26 chars)")
    ap.add_argument("--num-envs", type=int, default=64, help="Number of vectorized environments")
    args = ap.parse_args()

    env = PyGridChaseEnv(args.num_envs)
    srv = MetalPufferShmServer(
        shm_name=args.name,
        env_name=env.name,
        num_agents=args.num_envs,
        obs_dim=env.obs_dim,
        action_type=ACT_DISCRETE,
        branch_sizes=env.branch_sizes,
        metric_names=env.metric_names,
    )
    try:
        srv.serve(env)
    finally:
        srv.close()
        print(f"[mp_shm_client] Clean shutdown (/{srv.bare_name} unlinked).", flush=True)


if __name__ == "__main__":
    main()
