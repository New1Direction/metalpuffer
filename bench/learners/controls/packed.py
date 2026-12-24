"""Lossless summaries of PIN's completed rollout logs for the matched arm."""
import jax.numpy as jnp
from navix.agents.ppo import PPO


class PackedPPO(PPO):
    def update(self,state,x):
        # The upstream update includes both PPO epochs and all GAE, RNG
        # and optimizer work. No field of its output state is changed.
        after,logs = super().update(state,x)
        logs = dict(logs)
        done = logs.pop("agent/train/done_mask").astype(bool)
        reward = logs.pop("agent/train/returns")
        t = logs.pop("agent/train/lengths")
        nxt = jnp.concatenate([t[1:],after.env_state.t[None]],axis=0)
        valid = jnp.all(state.env_state.t == t[0])
        valid &= jnp.all(nxt == jnp.where(done,0,t+1))
        valid &= jnp.all(jnp.isfinite(reward) & (jnp.abs(reward)<=1))
        valid &= jnp.all(done | (reward == 0))
        # Nonzero rewards in these games have magnitude >= 0.1. They
        # are FP32 multiples of 2^-27. Two signed 32-bit sums avoid
        # enabling JAX x64 and recover their exact sum in host FP64.
        # The largest high sum is 800*16384 and low sum < 800*8192.
        if reward.shape != (50,16) or done.shape != (50,16):
            raise ValueError("Packed output requires a 50x16 matched rollout")
        scaled = reward*16384
        hi = scaled.astype(jnp.int32)
        residual = (scaled-hi.astype(reward.dtype))*8192
        lo = residual.astype(jnp.int32)
        valid &= jnp.all(lo.astype(reward.dtype) == residual)
        logs["agent/packed/ok"] = valid
        logs["agent/packed/hi"] = jnp.sum(hi,dtype=jnp.int32)
        logs["agent/packed/lo"] = jnp.sum(lo,dtype=jnp.int32)
        logs["agent/packed/done"] = jnp.packbits(done,axis=None,bitorder="big")
        return after,logs


def compress(agent):
    if type(agent) is not PPO or not agent.env.engine.spec.objects:
        raise ValueError("Only use with the pinned full-board matching adapter")
    return PackedPPO(hparams=agent.hparams,env=agent.env,network=agent.network)
