"""Single-policy PPO on the host build of the MetalHuman environment.

No Metal, MuJoCo rollouts, or evaluation seeds are used during training.
The training-only critic is separate. Export a deterministic PufferNet actor.
"""

import argparse
import csv
import ctypes as ct
import os
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn

N, HORIZON, BATCH, EPOCHS = 64, 128, 2048, 5
OBS, ACT, WIDTH = 88, 16, 128
GAMMA, LAMBDA, CLIP, KL = 0.99, 0.95, 0.2, 0.008


class World:
    def __init__(self, seed):
        self.lib = ct.CDLL("./build/walk.dylib")
        ptr = ct.c_void_p
        self.lib.mp_plugin_init.argtypes = [ptr, ptr, ptr, ptr, ct.c_uint, ct.c_uint64, ct.c_float]
        self.lib.mp_plugin_init.restype = None
        self.lib.mh_batch_step.argtypes = [ptr, ptr, ptr, ptr, ct.c_int]
        self.lib.mh_batch_step.restype = None
        self.lib.mh_infer.argtypes = [ct.c_char_p, ptr, ptr, ct.c_int]
        self.lib.mh_infer.restype = ct.c_int
        self.state = torch.zeros(N, 352, dtype=torch.uint8)
        self.obs = torch.zeros(N, OBS)
        self.lib.mp_plugin_init(self.state.data_ptr(), self.obs.data_ptr(), None, None, N, seed, 0)

    def step(self, action, result):
        self.lib.mh_batch_step(self.state.data_ptr(), action.data_ptr(),
                               self.obs.data_ptr(), result.data_ptr(), N)


class Moments:
    """Welford batch merge. Freeze the transform for an entire PPO update."""
    def __init__(self):
        self.count = 1
        self.mean = torch.zeros(OBS, dtype=torch.float64)
        self.m2 = torch.ones(OBS, dtype=torch.float64)

    def add(self, x):
        var, mean = torch.var_mean(x.double(), dim=0, correction=0)
        n = len(x)
        delta = mean - self.mean
        self.mean += delta * (n / (self.count + n))
        self.m2 += var * n + delta.square() * (self.count * n / (self.count + n))
        self.count += n

    def params(self):
        return self.mean.float(), (self.m2 / self.count + 1e-4).rsqrt().float()


def mlp(out, gain):
    layers = []
    for size in (OBS, WIDTH, WIDTH):
        layer = nn.Linear(size, WIDTH)
        nn.init.orthogonal_(layer.weight, 1.5)
        nn.init.zeros_(layer.bias)
        layers += [layer, nn.SiLU()]
    head = nn.Linear(WIDTH, out)
    nn.init.orthogonal_(head.weight, gain)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


def log_prob(sample, mean, logstd):
    # The same tanh transform occurs on both sides of each PPO ratio.
    # Its Jacobian and the normalizing constant cancel for the recorded draw.
    noise = (sample - mean) * (-logstd).exp()
    return -(0.5 * noise.square() + logstd).sum(-1)


@torch.no_grad()
def export(dest, world, actor, logstd, moments, examples):
    # MPW v3, MLP, continuous_tanh. A separate critic has no inference role.
    mean, inv = moments.params()
    header = [0x3157504D, 3, OBS, WIDTH, 2, 3, ACT] + [0]*8 + [ACT, 1] + [0]*8 + [1]
    with dest.open("wb") as stream:
        stream.write(struct.pack("<26I", *header))
        for tensor in [mean, inv, *actor.parameters(), logstd, torch.zeros(WIDTH+1)]:
            tensor.contiguous().numpy().astype("<f4", copy=False).tofile(stream)
    # Validate every export with the repository's actual C11 runtime.
    x = examples.contiguous()
    expected = actor(((x - mean) * inv).clamp(-10, 10)).clamp(-5, 5).tanh()
    got = torch.empty_like(expected)
    if not world.lib.mh_infer(os.fsencode(dest), x.data_ptr(), got.data_ptr(), len(x)):
        raise RuntimeError("PufferNet could not read the MPW")
    error = float((got - expected).abs().max())
    if not error < 2e-4:
        raise RuntimeError(f"MPW inference mismatch {error}")
    return error


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--updates", type=int, required=True, help="total, including resumed updates")
    cli.add_argument("--out", type=Path, default=Path("build/ppo"))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True, parents=True)
    world = World(7)
    actor, critic = mlp(ACT, 0.01), mlp(1, 1.)
    logstd = nn.Parameter(torch.full((ACT,), -0.8))
    policy = [*actor.parameters(), logstd]
    pi_opt = torch.optim.Adam(policy, lr=3e-4, eps=1e-5)
    vf_opt = torch.optim.Adam(critic.parameters(), lr=1e-3, eps=1e-5)
    moments = Moments()
    checkpoint = args.out / "train.pt"
    start = 0
    if args.resume:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        with torch.no_grad():
            logstd.copy_(ck["logstd"])
        pi_opt.load_state_dict(ck["pi_opt"])
        vf_opt.load_state_dict(ck["vf_opt"])
        moments.__dict__.update(ck["moments"])
        world.state.copy_(ck["state"])
        world.obs.copy_(ck["obs"])
        torch.set_rng_state(ck["rng"])
        start = ck["update"]
    elif checkpoint.exists():
        raise FileExistsError("use --resume or a new --out directory")
    if args.updates <= start:
        raise ValueError("increase --updates")
    log = (args.out / "training.csv").open("a" if start else "w")
    writer = csv.writer(log, lineterminator="\n")
    if not start:
        writer.writerow("update transitions episodes height tilt nonfoot invalid survived "
                        "mean_ticks mean_x mean_return kl lr std value_loss export_error".split())

    def array(*shape):
        return torch.empty(HORIZON, N, *shape)

    raw, obs, draws, means = array(OBS), array(OBS), array(ACT), array(ACT)
    values, old_lp, advantage, result = array(), array(), array(), array(5)
    for update in range(start+1, args.updates+1):
        mean, inv = moments.params()
        with torch.no_grad():
            prev_std = logstd.clone()
            for t in range(HORIZON):
                raw[t].copy_(world.obs)
                obs[t] = ((world.obs - mean) * inv).clamp(-10, 10)
                means[t] = actor(obs[t])
                values[t] = critic(obs[t]).squeeze(-1)
                draws[t] = means[t] + prev_std.exp() * torch.randn(N, ACT)
                old_lp[t] = log_prob(draws[t], means[t], prev_std)
                world.step(draws[t].tanh(), result[t])
            if not (raw.isfinite().all() and result.isfinite().all() and old_lp.isfinite().all()):
                raise RuntimeError(f"nonfinite rollout at update {update}")
            next_value = critic(((world.obs - mean) * inv).clamp(-10, 10)).squeeze(-1)
            gae = 0
            for t in reversed(range(HORIZON)):
                live = (result[t, :, 1] == 0).float()
                delta = 0.1*result[t, :, 0] + GAMMA*live*next_value - values[t]
                gae = delta + GAMMA*LAMBDA*live*gae
                advantage[t] = gae
                next_value = values[t]
            returns = (values + advantage).flatten()
            adv = (advantage.flatten() - advantage.mean()) / (advantage.std() + 1e-8)
            x, z, lp = obs.view(-1, OBS), draws.view(-1, ACT), old_lp.flatten()

        for epoch in range(EPOCHS):
            for idx in torch.randperm(len(x)).split(BATCH):
                inp = x[idx]
                mu = actor(inp)
                ratio = (log_prob(z[idx], mu, logstd) - lp[idx]).exp()
                objective = torch.minimum(ratio*adv[idx], ratio.clamp(1-CLIP, 1+CLIP)*adv[idx])
                actor_loss = -objective.mean() + 0.0005*mu.square().sum(-1).mean()
                pi_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(policy, 1., error_if_nonfinite=True)
                pi_opt.step()
                with torch.no_grad():
                    logstd.clamp_(-2.8, 0.)
                value_loss = (critic(inp).squeeze(-1) - returns[idx]).square().mean()
                vf_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
                vf_opt.step()

        with torch.no_grad():
            diff = (actor(x) - means.view(-1, ACT)).square()
            kl = (logstd - prev_std + (diff + (2*prev_std).exp()) /
                  (2*(2*logstd).exp()) - 0.5).sum(-1).mean().item()
            lr = pi_opt.param_groups[0]["lr"]
            if kl > 2*KL:
                lr = max(1.5e-5, lr/1.5)
            elif kl < KL/2:
                lr = min(1e-3, lr*1.5)
            pi_opt.param_groups[0]["lr"] = lr
            moments.add(raw.view(-1, OBS))
            ends = result[result[..., 1] != 0]
            counts = torch.bincount(ends[:, 1].long(), minlength=6).tolist()[1:]
            summary = ends[:, 2:].mean(0).tolist() if len(ends) else [0., 0., 0.]
            err = ""
            save = update == 1 or update % 25 == 0 or update == args.updates
            if save:
                err = export(args.out / f"actor-{update:05d}.mpw", world, actor, logstd, moments, raw[-1])
                torch.save(dict(update=update, actor=actor.state_dict(), critic=critic.state_dict(),
                                logstd=logstd.detach(), pi_opt=pi_opt.state_dict(), vf_opt=vf_opt.state_dict(),
                                moments=vars(moments), state=world.state, obs=world.obs, rng=torch.get_rng_state()),
                           checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
            writer.writerow([update, update*N*HORIZON, len(ends), *counts, *summary, kl, lr,
                             logstd.exp().mean().item(), value_loss.item(), err])
            log.flush()
            if counts[3]:
                raise RuntimeError(f"invalid simulation at update {update}")
            if save:
                print(f"update {update}  ended {len(ends)}  full {counts[-1]}  "
                      f"mean ticks {summary[0]:.2f}  mean m {summary[1]:.3f}  KL {kl:.5f}", flush=True)
    log.close()


if __name__ == "__main__":
    main()
