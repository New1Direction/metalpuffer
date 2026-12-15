// metalpuffer — Zero-dependency Browser & Node.js ESM Inference Runtime for PufferNet
// Matches shaders/puffernet.metal bit-for-bit in float32 (SiLU Encoder -> Lx[MinGRU + Highway] -> Actor/Critic)
// Supports Discrete, MultiDiscrete, Continuous Gaussian, and exported obs_rms normalization.
//
// Usage (JSON):
//   import { PufferNet } from './puffernet.js';
//   const net = PufferNet.fromJSON(await fetch('./policy.json').then(r => r.json()));
//   const state = net.createState();
//   const { action, value } = net.step(obs, state, { deterministic: true });
//
// Usage (Binary .mpw):
//   const net = PufferNet.fromMPW(await fetch('./policy.mpw').then(r => r.arrayBuffer()));

const ACT_DISCRETE = 0;
const ACT_MULTIDISCRETE = 1;
const ACT_CONTINUOUS = 2;

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function clamp(x, lo, hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

function randn(rng) {
  let u1 = rng();
  if (u1 < 1e-7) u1 = 1e-7;
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(6.283185307179586 * u2);
}

export class PufferNet {
  constructor(spec) {
    this.obsDim = spec.obsDim;
    this.hiddenSize = spec.hiddenSize;
    this.numLayers = spec.numLayers;
    this.actionType = spec.actionType; // 0=discrete, 1=multidiscrete, 2=continuous
    this.actionBranches = spec.actionBranches;
    this.branchSizes = spec.branchSizes;
    this.actorOutDim = spec.actorOutDim;
    this.hasObsRms = Boolean(spec.hasObsRms);
    this.rmsMean = spec.rmsMean || null;
    this.rmsInvStd = spec.rmsInvStd || null;

    this.W_enc = spec.W_enc;
    this.b_enc = spec.b_enc;
    this.layers = spec.layers; // [{ W_blk: Float32Array, b_blk: Float32Array }]
    this.W_actor = spec.W_actor;
    this.b_actor = spec.b_actor;
    this.logStd = spec.logStd || null;
    this.W_critic = spec.W_critic;
    this.b_critic = spec.b_critic;

    // Reusable zero-allocation scratch buffers
    this._obs = new Float32Array(this.obsDim);
    this._xA = new Float32Array(this.hiddenSize);
    this._xB = new Float32Array(this.hiddenSize);
    this._proj = new Float32Array(3 * this.hiddenSize);
    this._head = new Float32Array(this.actorOutDim);
  }

  static fromJSON(obj) {
    if (!obj || obj.format !== 'metalpuffer-infer-v1') {
      throw new Error(`Unsupported PufferNet JSON format: ${obj && obj.format}`);
    }
    let actionType = ACT_DISCRETE;
    if (obj.action_type === 'multidiscrete') actionType = ACT_MULTIDISCRETE;
    else if (obj.action_type === 'continuous') actionType = ACT_CONTINUOUS;

    const layers = obj.layers.map((l) => ({
      W_blk: Float32Array.from(l.W_blk),
      b_blk: Float32Array.from(l.b_blk),
    }));

    return new PufferNet({
      obsDim: obj.obs_dim,
      hiddenSize: obj.hidden_size,
      numLayers: obj.num_layers,
      actionType,
      actionBranches: obj.action_branches,
      branchSizes: Uint32Array.from(obj.branch_sizes),
      actorOutDim: obj.actor_out_dim,
      hasObsRms: obj.has_obs_rms && obj.obs_rms,
      rmsMean: obj.has_obs_rms && obj.obs_rms ? Float32Array.from(obj.obs_rms.mean) : null,
      rmsInvStd: obj.has_obs_rms && obj.obs_rms ? Float32Array.from(obj.obs_rms.inv_std) : null,
      W_enc: Float32Array.from(obj.W_enc),
      b_enc: Float32Array.from(obj.b_enc),
      layers,
      W_actor: Float32Array.from(obj.W_actor),
      b_actor: Float32Array.from(obj.b_actor),
      logStd: obj.log_std ? Float32Array.from(obj.log_std) : null,
      W_critic: Float32Array.from(obj.W_critic),
      b_critic: Float32Array.from(obj.b_critic),
    });
  }

  static fromMPW(buffer) {
    const ab = buffer instanceof ArrayBuffer ? buffer : buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
    const dv = new DataView(ab);
    const magic = dv.getUint32(0, true);
    const version = dv.getUint32(4, true);
    if (magic !== 0x3157504d || version !== 1) {
      throw new Error(`Invalid .mpw header: magic=0x${magic.toString(16)} version=${version}`);
    }
    const obsDim = dv.getUint32(8, true);
    const hiddenSize = dv.getUint32(12, true);
    const numLayers = dv.getUint32(16, true);
    const actionType = dv.getUint32(20, true);
    const actionBranches = dv.getUint32(24, true);
    const branchSizes = new Uint32Array(8);
    for (let i = 0; i < 8; i++) branchSizes[i] = dv.getUint32(28 + i * 4, true);
    const actorOutDim = dv.getUint32(60, true);
    const hasObsRms = dv.getUint32(64, true) !== 0;

    let off = 68;
    const readF32 = (count) => {
      const out = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        out[i] = dv.getFloat32(off, true);
        off += 4;
      }
      return out;
    };

    const rmsMean = hasObsRms ? readF32(obsDim) : null;
    const rmsInvStd = hasObsRms ? readF32(obsDim) : null;
    const W_enc = readF32(hiddenSize * obsDim);
    const b_enc = readF32(hiddenSize);
    const layers = [];
    for (let l = 0; l < numLayers; l++) {
      const W_blk = readF32(3 * hiddenSize * hiddenSize);
      const b_blk = readF32(3 * hiddenSize);
      layers.push({ W_blk, b_blk });
    }
    const W_actor = readF32(actorOutDim * hiddenSize);
    const b_actor = readF32(actorOutDim);
    const logStd = actionType === ACT_CONTINUOUS ? readF32(actionBranches) : null;
    const W_critic = readF32(hiddenSize);
    const b_critic = readF32(1);

    return new PufferNet({
      obsDim,
      hiddenSize,
      numLayers,
      actionType,
      actionBranches,
      branchSizes,
      actorOutDim,
      hasObsRms,
      rmsMean,
      rmsInvStd,
      W_enc,
      b_enc,
      layers,
      W_actor,
      b_actor,
      logStd,
      W_critic,
      b_critic,
    });
  }

  createState() {
    const h = Array.from({ length: this.numLayers }, () => new Float32Array(this.hiddenSize));
    return {
      h,
      reset() {
        for (let l = 0; l < h.length; l++) h[l].fill(0);
      },
    };
  }

  // Runs a single recurrent inference step and mutates `state.h` in place.
  // opts: { done?: boolean, deterministic?: boolean, rng?: () => number }
  step(obs, state, opts = {}) {
    const done = Boolean(opts.done);
    const deterministic = opts.deterministic !== undefined ? Boolean(opts.deterministic) : true;
    const rng = opts.rng || Math.random;

    const D = this.obsDim;
    const H = this.hiddenSize;
    const L = this.numLayers;
    const O = this.actorOutDim;

    // 1. Optional obs_rms normalization
    const xObs = this._obs;
    if (this.hasObsRms) {
      const m = this.rmsMean;
      const is = this.rmsInvStd;
      for (let d = 0; d < D; d++) {
        xObs[d] = clamp((obs[d] - m[d]) * is[d], -10.0, 10.0);
      }
    } else {
      for (let d = 0; d < D; d++) xObs[d] = obs[d];
    }

    // 2. Encoder: SiLU(W_enc @ xObs + b_enc)
    let xIn = this._xA;
    let xOut = this._xB;
    const W_enc = this.W_enc;
    const b_enc = this.b_enc;
    for (let h = 0; h < H; h++) {
      let acc = b_enc[h];
      const row = h * D;
      for (let d = 0; d < D; d++) acc += W_enc[row + d] * xObs[d];
      xIn[h] = acc * sigmoid(acc);
    }

    // 3. Stacked Fused [MinGRU + Highway] blocks
    const proj = this._proj;
    const threeH = 3 * H;
    for (let l = 0; l < L; l++) {
      const { W_blk, b_blk } = this.layers[l];
      const hPrev = state.h[l];
      for (let o = 0; o < threeH; o++) {
        let acc = b_blk[o];
        const row = o * H;
        for (let k = 0; k < H; k++) acc += W_blk[row + k] * xIn[k];
        proj[o] = acc;
      }
      for (let h = 0; h < H; h++) {
        const z = sigmoid(proj[h]);
        const hTilde = Math.tanh(proj[H + h]);
        const hIn = done ? 0.0 : hPrev[h];
        const hNew = (1.0 - z) * hIn + z * hTilde;
        hPrev[h] = hNew;
        const g = sigmoid(proj[2 * H + h]);
        xOut[h] = g * hNew + (1.0 - g) * xIn[h];
      }
      const tmp = xIn;
      xIn = xOut;
      xOut = tmp;
    }

    // 4. Actor & Critic heads
    const head = this._head;
    const W_actor = this.W_actor;
    const b_actor = this.b_actor;
    for (let o = 0; o < O; o++) {
      let acc = b_actor[o];
      const row = o * H;
      for (let k = 0; k < H; k++) acc += W_actor[row + k] * xIn[k];
      head[o] = acc;
    }
    let value = this.b_critic[0];
    const W_critic = this.W_critic;
    for (let k = 0; k < H; k++) value += W_critic[k] * xIn[k];

    // 5. Decode action
    if (this.actionType === ACT_CONTINUOUS) {
      const K = this.actionBranches;
      const actions = new Float32Array(K);
      for (let d = 0; d < K; d++) {
        if (deterministic) {
          actions[d] = head[d];
        } else {
          const ls = clamp(this.logStd[d], -4.0, 1.5);
          actions[d] = head[d] + Math.exp(ls) * randn(rng);
        }
      }
      return { action: actions, actions, mean: head.slice(), value };
    }

    const K = this.actionBranches;
    const actions = new Int32Array(K);
    let off = 0;
    for (let br = 0; br < K; br++) {
      const bs = this.branchSizes[br];
      let maxL = head[off];
      let best = 0;
      for (let a = 1; a < bs; a++) {
        if (head[off + a] > maxL) {
          maxL = head[off + a];
          best = a;
        }
      }
      if (deterministic) {
        actions[br] = best;
      } else {
        let sumE = 0.0;
        for (let a = 0; a < bs; a++) sumE += Math.exp(head[off + a] - maxL);
        const u = rng() * sumE;
        let cdf = 0.0;
        let chosen = bs - 1;
        for (let a = 0; a < bs; a++) {
          cdf += Math.exp(head[off + a] - maxL);
          if (u < cdf) {
            chosen = a;
            break;
          }
        }
        actions[br] = chosen;
      }
      off += bs;
    }

    if (this.actionType === ACT_DISCRETE) {
      return { action: actions[0], actions, logits: head.slice(), value };
    }
    return { action: actions, actions, logits: head.slice(), value };
  }
}

export default PufferNet;
