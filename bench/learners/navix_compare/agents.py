"""Use the pinned NAVIX PPO loop unchanged for both registered workloads."""
from dataclasses import dataclass
import subprocess
from pathlib import Path

import distrax
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import navix as nx
from navix.agents.ppo import PPO, PPOHparams
from navix.agents.models import ActorCritic

from bridge import D, H, E, T, PASSES, Engine, NAMES, PIN


def check_pin():
    checkout = Path(nx.__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=checkout,text=True).strip()
    if git("rev-parse","HEAD")!=PIN or git("status","--porcelain","--","navix","assets","benchmarks"):
        raise RuntimeError(f"Expected an unmodified NAVIX checkout at {PIN}")
    return PIN


def key_set(seeds):
    return jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds,jnp.uint32))


def key_lookup(keys,values):
    # Only connect initialization and reset keys to the common seed plan.
    # All live training actions and minibatch permutations still use JAX.
    table = {tuple(k):v for k,v in zip(np.asarray(keys).reshape(-1,2),values,strict=True)}
    if len(table)!=len(values):
        raise RuntimeError("JAX initialization key collision")
    def lookup(batch):
        batch = np.asarray(batch)
        return np.asarray([table[tuple(k)] for k in batch.reshape(-1,2)],np.uint32).reshape(
            batch.shape[:-1]+np.shape(values[0]))
    return lookup


class Frame(struct.PyTreeNode):
    state: jax.Array
    observation: jax.Array
    t: jax.Array
    reward: jax.Array
    flags: jax.Array

    @property
    def info(self):
        # Registered Farama rewards occur exclusively at episode end.
        return {"return":self.reward}

    def is_start(self):
        return self.t == 0

    def is_done(self):
        return self.flags != 0


@dataclass(frozen=True)
class Space:
    dim: int

    def sample(self,key):
        return jnp.zeros((self.dim,),jnp.float32)


class Environment:
    gamma = 1.

    def __init__(self,engine,reset_map):
        self.engine = engine
        self.reset_map = reset_map
        self.observation_space = Space(engine.spec.inputs)
        s = jax.ShapeDtypeStruct
        self.result = (s((engine.words,),jnp.uint32),s((engine.spec.inputs,),jnp.float32),
                       s((),jnp.int32),s((),jnp.float32),s((),jnp.int32))

    def _reset(self,keys):
        return self.engine.advance(self.reset_map(keys))

    def reset(self,key):
        return Frame(*jax.pure_callback(self._reset,self.result,key,vmap_method="broadcast_all"))

    def step(self,frame,action):
        return Frame(*jax.pure_callback(self.engine.advance,self.result,frame.state,action,
                                        vmap_method="broadcast_all"))


def predict(w,x):
    """Exact layout of the requested Metal MLP, including padding."""
    h,layers = (H,2) if x.shape[-1]==D else (32,1)
    for _ in range(layers):
        d = x.shape[-1]
        x = jnp.tanh(w[:h*d].reshape(h,d) @ x + w[h*d:h*(d+1)])
        w = w[h*(d+1):]
    return w[:8*h].reshape(8,h) @ x + w[8*h:]


class SharedTrunk:
    """One actor-critic trunk within each agent. No weights across agents."""
    def __init__(self,engine,init_map):
        self.engine = engine
        self.init_map = init_map

    def initial_carry(self,shape,dtype):
        return ()

    def _init(self,keys):
        return self.engine.weights(self.init_map(keys))

    def init(self,key,carry,x,first):
        spec = jax.ShapeDtypeStruct((self.engine.spec.params,),jnp.float32)
        return {"params":jax.pure_callback(self._init,spec,key,vmap_method="broadcast_all")}

    def apply(self,params,carry,x,first,method=None):
        y = predict(params["params"],x)
        dist = distrax.Categorical(logits=y[:self.engine.actions])
        if method=="policy":
            return carry,dist
        if method=="value":
            return carry,y[7]
        return carry,(dist,y[7])


def matched(task,seeds,keys,budget,objects=False):
    jax.config.update("jax_default_matmul_precision","highest")
    if budget< E*T or budget%(E*T):
        raise ValueError("Matched PPO requires full rollouts")
    # This reproduces the init and reset key splitting in PPO.train.
    @jax.vmap
    def split(key):
        key,model = jax.random.split(key)
        key,game = jax.random.split(key)
        return model,jax.random.split(game,E)
    init,reset = split(keys)
    pairs = [(seed,e) for seed in seeds for e in range(E)]
    engine = Engine(task,objects)
    spec = engine.spec
    env = Environment(engine,key_lookup(reset,pairs))
    model = SharedTrunk(engine,key_lookup(init,seeds))
    h = PPOHparams(budget=budget,num_envs=E,num_steps=T,num_epochs=PASSES,num_minibatches=1,
                   lr=spec.lr,gae_lambda=.95,clip_eps=.2,ent_coef=spec.entropy,vf_coef=spec.vf,max_grad_norm=.5,
                   normalise_advantage=spec.normalize,clip_value_loss=True,anneal_lr=True)
    return PPO(hparams=h,env=env,network=model)


def stock(task,budget):
    # Stock MDP mode as in benchmarks/1M/navix-ppo/run.py at PIN.
    base = nx.make(NAMES[task],observation_fn=nx.observations.symbolic)
    shape = (int(np.prod(base.observation_space.shape)),)
    env = base.replace(observation_fn=lambda state: jnp.ravel(base.observation_fn(state)),
                       observation_space=base.observation_space.replace(shape=shape))
    h = PPOHparams(budget=budget,num_envs=E)
    if budget < h.num_steps*h.num_envs:
        raise ValueError("Budget below one complete stock rollout")
    return PPO(hparams=h,network=ActorCritic(action_dim=len(env.action_set)),env=env)
