// metalpuffer — Zero-dependency Browser & Node.js ESM Inference Runtime for PufferNet
// Matches shaders/puffernet.metal bit-for-bit in float32:
//   Optional obs_rms -> Optional 2-layer 3x3 Conv2D+SiLU or Permutation-Invariant Entity Cross-Attention ->
//   SiLU Encoder -> Lx[MinGRU + Highway or MLP] -> Actor (Discrete/MultiDiscrete/Continuous + Action Masking) & Critic (Raw/Symlog)
//
// Supports v1, v2, v3, v4, and v5 JSON (.json) and binary (.mpw) exported weights (MinGRU+Highway, MLP, Conv2D, Entity Cross+Self-Attn).

const ACT_DISCRETE = 0;
const ACT_MULTIDISCRETE = 1;
const ACT_CONTINUOUS = 2;
const ACT_CONTINUOUS_TANH = 3;
const ARCH_MINGRU = 0;
const ARCH_MLP = 1;

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function clamp(x, lo, hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

function symexp(x) {
  const ax = Math.min(Math.abs(x), 20.0);
  const mag = Math.exp(ax) - 1.0;
  return x < 0 ? -mag : mag;
}

function randn(rng) {
  let u1 = rng();
  if (u1 < 1e-7) u1 = 1e-7;
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(6.283185307179586 * u2);
}

function conv2d3x3Silu(x, W, b, out, C_in, H_in, W_in, C_out, H_out, W_out, stride) {
  const hwIn = H_in * W_in;
  const hwOut = H_out * W_out;
  for (let oc = 0; oc < C_out; oc++) {
    const ocOutBase = oc * hwOut;
    const bVal = b[oc];
    for (let oh = 0; oh < H_out; oh++) {
      const ih0 = oh * stride - 1;
      for (let ow = 0; ow < W_out; ow++) {
        const iw0 = ow * stride - 1;
        let acc = bVal;
        for (let ic = 0; ic < C_in; ic++) {
          const wBase = (oc * C_in + ic) * 9;
          const cBase = ic * hwIn;
          for (let kh = 0; kh < 3; kh++) {
            const ih = ih0 + kh;
            if (ih < 0 || ih >= H_in) continue;
            const rowBase = cBase + ih * W_in;
            for (let kw = 0; kw < 3; kw++) {
              const iw = iw0 + kw;
              if (iw < 0 || iw >= W_in) continue;
              acc += x[rowBase + iw] * W[wBase + kh * 3 + kw];
            }
          }
        }
        out[ocOutBase + oh * W_out + ow] = acc * sigmoid(acc);
      }
    }
  }
}

export class PufferNet {
  constructor(spec) {
    this.obsDim = spec.obsDim;
    this.hiddenSize = spec.hiddenSize;
    this.numLayers = spec.numLayers;
    this.archType = spec.archType || ARCH_MINGRU;
    this.actionType = spec.actionType;
    this.actionBranches = spec.actionBranches;
    this.branchSizes = spec.branchSizes;
    this.actorOutDim = spec.actorOutDim;
    this.hasObsRms = Boolean(spec.hasObsRms);
    this.useSymlog = Boolean(spec.useSymlog);
    this.rmsMean = spec.rmsMean || null;
    this.rmsInvStd = spec.rmsInvStd || null;
    this.conv = spec.conv || null;
    this.entity = spec.entity || null;
    this.encInDim = this.conv
      ? (this.conv.c2 * this.conv.h2 * this.conv.w2 + this.conv.flatDim)
      : (this.entity ? (this.entity.egoDim + 2 * this.entity.embedDim) : this.obsDim);

    this.W_enc = spec.W_enc;
    this.b_enc = spec.b_enc;
    this.layers = spec.layers;
    this.W_actor = spec.W_actor;
    this.b_actor = spec.b_actor;
    this.logStd = spec.logStd || null;
    this.W_critic = spec.W_critic;
    this.b_critic = spec.b_critic;

    // Reusable zero-allocation scratch buffers
    this._obs = new Float32Array(this.obsDim);
    this._c1Out = this.conv ? new Float32Array(this.conv.c1 * this.conv.h1 * this.conv.w1) : null;
    this._c2Out = this.conv ? new Float32Array(this.conv.c2 * this.conv.h2 * this.conv.w2) : null;
    this._entQ = this.entity ? new Float32Array(this.entity.embedDim) : null;
    this._entH = this.entity ? new Float32Array(this.entity.maxEntities * this.entity.embedDim) : null;
    this._entSaQkv = (this.entity && this.entity.selfAttn) ? new Float32Array(this.entity.maxEntities * 3 * this.entity.embedDim) : null;
    this._entSaCtx = (this.entity && this.entity.selfAttn) ? new Float32Array(this.entity.maxEntities * this.entity.embedDim) : null;
    this._entKV = this.entity ? new Float32Array(this.entity.maxEntities * 2 * this.entity.embedDim) : null;
    this._entMask = this.entity ? new Uint8Array(this.entity.maxEntities) : null;
    this._entScores = this.entity ? new Float32Array(this.entity.maxEntities) : null;
    this._entAttn = this.entity ? new Float32Array(this.entity.maxEntities) : null;
    this._encIn = (this.conv || this.entity) ? new Float32Array(this.encInDim) : null;
    this._xA = new Float32Array(this.hiddenSize);
    this._xB = new Float32Array(this.hiddenSize);
    this._proj = new Float32Array(3 * this.hiddenSize);
    this._head = new Float32Array(this.actorOutDim);
  }

  static fromJSON(obj) {
    if (!obj || (obj.format !== 'metalpuffer-infer-v1' && obj.format !== 'metalpuffer-infer-v2')) {
      throw new Error(`Unsupported PufferNet JSON format: ${obj && obj.format}`);
    }
    let actionType = ACT_DISCRETE;
    if (obj.action_type === 'multidiscrete') actionType = ACT_MULTIDISCRETE;
    else if (obj.action_type === 'continuous') actionType = ACT_CONTINUOUS;
    else if (obj.action_type === 'continuous_tanh') actionType = ACT_CONTINUOUS_TANH;

    let conv = null;
    if (obj.conv && obj.conv.c_in > 0) {
      conv = {
        cIn: obj.conv.c_in, hIn: obj.conv.h_in, wIn: obj.conv.w_in,
        c1: obj.conv.c1, h1: obj.conv.h1, w1: obj.conv.w1, s1: obj.conv.s1,
        c2: obj.conv.c2, h2: obj.conv.h2, w2: obj.conv.w2, s2: obj.conv.s2,
        flatDim: obj.conv.flat_dim || 0,
        W_c1: Float32Array.from(obj.conv.W_c1),
        b_c1: Float32Array.from(obj.conv.b_c1),
        W_c2: Float32Array.from(obj.conv.W_c2),
        b_c2: Float32Array.from(obj.conv.b_c2),
      };
    }

    let entity = null;
    if (!conv && obj.entity && obj.entity.ego_dim > 0) {
      const selfAttn = Boolean(obj.entity.self_attn);
      entity = {
        egoDim: obj.entity.ego_dim,
        maxEntities: obj.entity.max_entities,
        entDim: obj.entity.ent_dim,
        embedDim: obj.entity.embed_dim,
        numHeads: obj.entity.num_heads,
        selfAttn,
        W_ent: Float32Array.from(obj.entity.W_ent),
        b_ent: Float32Array.from(obj.entity.b_ent),
        W_sa_qkv: selfAttn ? Float32Array.from(obj.entity.W_sa_qkv) : null,
        b_sa_qkv: selfAttn ? Float32Array.from(obj.entity.b_sa_qkv) : null,
        W_sa_out: selfAttn ? Float32Array.from(obj.entity.W_sa_out) : null,
        b_sa_out: selfAttn ? Float32Array.from(obj.entity.b_sa_out) : null,
        W_q: Float32Array.from(obj.entity.W_q),
        b_q: Float32Array.from(obj.entity.b_q),
        W_kv: Float32Array.from(obj.entity.W_kv),
        b_kv: Float32Array.from(obj.entity.b_kv),
      };
    }

    const layers = obj.layers.map((l) => ({
      W_blk: Float32Array.from(l.W_blk),
      b_blk: Float32Array.from(l.b_blk),
    }));

    return new PufferNet({
      obsDim: obj.obs_dim,
      hiddenSize: obj.hidden_size,
      numLayers: obj.num_layers,
      archType: obj.arch === 'mlp' ? ARCH_MLP : ARCH_MINGRU,
      actionType,
      actionBranches: obj.action_branches,
      branchSizes: Uint32Array.from(obj.branch_sizes),
      actorOutDim: obj.actor_out_dim,
      hasObsRms: obj.has_obs_rms && obj.obs_rms,
      useSymlog: Boolean(obj.use_symlog),
      rmsMean: obj.has_obs_rms && obj.obs_rms ? Float32Array.from(obj.obs_rms.mean) : null,
      rmsInvStd: obj.has_obs_rms && obj.obs_rms ? Float32Array.from(obj.obs_rms.inv_std) : null,
      conv,
      entity,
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
    if (magic !== 0x3157504d || version < 1 || version > 5) {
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

    let useSymlog = false;
    let convMeta = null;
    let entMeta = null;
    let archType = ARCH_MINGRU;
    let off = 68;
    if (version >= 2) {
      useSymlog = dv.getUint32(68, true) !== 0;
      const cIn = dv.getUint32(72, true);
      const hIn = dv.getUint32(76, true);
      const wIn = dv.getUint32(80, true);
      const c1 = dv.getUint32(84, true);
      const c2 = dv.getUint32(88, true);
      const s1 = dv.getUint32(92, true);
      const s2 = dv.getUint32(96, true);
      off = 100;
      if (version >= 3) {
        archType = dv.getUint32(100, true);
        off = 104;
      }
      if (version >= 4) {
        const egoDim = dv.getUint32(104, true);
        const maxEntities = dv.getUint32(108, true);
        const entDim = dv.getUint32(112, true);
        const embedDim = dv.getUint32(116, true);
        const numHeads = dv.getUint32(120, true);
        let selfAttn = false;
        off = 124;
        if (version >= 5) {
          selfAttn = dv.getUint32(124, true) !== 0;
          off = 128;
        }
        if (egoDim > 0 && maxEntities > 0 && entDim >= 2 && embedDim > 0 && numHeads > 0) {
          entMeta = { egoDim, maxEntities, entDim, embedDim, numHeads, selfAttn };
        }
      }
      if (cIn > 0 && hIn > 0 && wIn > 0) {
        const h1 = Math.floor((hIn - 1) / s1) + 1;
        const w1 = Math.floor((wIn - 1) / s1) + 1;
        const h2 = Math.floor((h1 - 1) / s2) + 1;
        const w2 = Math.floor((w1 - 1) / s2) + 1;
        convMeta = { cIn, hIn, wIn, c1, h1, w1, s1, c2, h2, w2, s2, flatDim: obsDim - cIn * hIn * wIn };
      }
    }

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
    let conv = null;
    if (convMeta) {
      conv = {
        ...convMeta,
        W_c1: readF32(convMeta.c1 * convMeta.cIn * 9),
        b_c1: readF32(convMeta.c1),
        W_c2: readF32(convMeta.c2 * convMeta.c1 * 9),
        b_c2: readF32(convMeta.c2),
      };
    }
    let entity = null;
    if (!conv && entMeta) {
      const Dm = entMeta.embedDim;
      const W_ent = readF32(Dm * entMeta.entDim);
      const b_ent = readF32(Dm);
      const W_sa_qkv = entMeta.selfAttn ? readF32(3 * Dm * Dm) : null;
      const b_sa_qkv = entMeta.selfAttn ? readF32(3 * Dm) : null;
      const W_sa_out = entMeta.selfAttn ? readF32(Dm * Dm) : null;
      const b_sa_out = entMeta.selfAttn ? readF32(Dm) : null;
      entity = {
        ...entMeta,
        W_ent,
        b_ent,
        W_sa_qkv,
        b_sa_qkv,
        W_sa_out,
        b_sa_out,
        W_q: readF32(Dm * entMeta.egoDim),
        b_q: readF32(Dm),
        W_kv: readF32(2 * Dm * Dm),
        b_kv: readF32(2 * Dm),
      };
    }
    const encInDim = conv
      ? (conv.c2 * conv.h2 * conv.w2 + conv.flatDim)
      : (entity ? (entity.egoDim + 2 * entity.embedDim) : obsDim);
    const W_enc = readF32(hiddenSize * encInDim);
    const b_enc = readF32(hiddenSize);
    const blkOut = archType === ARCH_MLP ? hiddenSize : 3 * hiddenSize;
    const layers = [];
    for (let l = 0; l < numLayers; l++) {
      const W_blk = readF32(blkOut * hiddenSize);
      const b_blk = readF32(blkOut);
      layers.push({ W_blk, b_blk });
    }
    const W_actor = readF32(actorOutDim * hiddenSize);
    const b_actor = readF32(actorOutDim);
    const logStd = (actionType === ACT_CONTINUOUS || actionType === ACT_CONTINUOUS_TANH) ? readF32(actionBranches) : null;
    const W_critic = readF32(hiddenSize);
    const b_critic = readF32(1);

    return new PufferNet({
      obsDim,
      hiddenSize,
      numLayers,
      archType,
      actionType,
      actionBranches,
      branchSizes,
      actorOutDim,
      hasObsRms,
      useSymlog,
      rmsMean,
      rmsInvStd,
      conv,
      entity,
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

  // Runs one recurrent inference step and mutates `state.h` in place.
  // opts: { done?: boolean, deterministic?: boolean, mask?: ArrayLike<number>, rng?: () => number }
  step(obs, state, opts = {}) {
    const done = Boolean(opts.done);
    const deterministic = opts.deterministic !== undefined ? Boolean(opts.deterministic) : true;
    const mask = opts.mask || null;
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
      for (let d = 0; d < D; d++) xObs[d] = clamp((obs[d] - m[d]) * is[d], -10.0, 10.0);
    } else {
      for (let d = 0; d < D; d++) xObs[d] = obs[d];
    }

    // 2. Optional 2-layer Spatial Conv2D + hybrid flat concat
    let encVec = xObs;
    const E = this.encInDim;
    if (this.conv) {
      const c = this.conv;
      conv2d3x3Silu(xObs, c.W_c1, c.b_c1, this._c1Out, c.cIn, c.hIn, c.wIn, c.c1, c.h1, c.w1, c.s1);
      conv2d3x3Silu(this._c1Out, c.W_c2, c.b_c2, this._c2Out, c.c1, c.h1, c.w1, c.c2, c.h2, c.w2, c.s2);
      const convDim = this._c2Out.length;
      const flatOff = c.cIn * c.hIn * c.wIn;
      this._encIn.set(this._c2Out, 0);
      for (let f = 0; f < c.flatDim; f++) this._encIn[convDim + f] = xObs[flatOff + f];
      encVec = this._encIn;
    } else if (this.entity) {
      const ent = this.entity;
      const ego = ent.egoDim;
      const K = ent.maxEntities;
      const ed = ent.entDim;
      const Dm = ent.embedDim;
      const nH = ent.numHeads;
      const dh = Dm / nH;
      const invSqrtDh = 1.0 / Math.sqrt(dh);
      const qBuf = this._entQ;
      const entH = this._entH;
      const kvBuf = this._entKV;
      const emask = this._entMask;
      const scores = this._entScores;
      const attn = this._entAttn;

      for (let d = 0; d < ego; d++) this._encIn[d] = xObs[d];
      for (let m = 0; m < Dm; m++) {
        let acc = ent.b_q[m];
        const row = m * ego;
        for (let d = 0; d < ego; d++) acc += ent.W_q[row + d] * xObs[d];
        qBuf[m] = acc;
      }

      let active = 0;
      for (let e = 0; e < K; e++) {
        const eOff = ego + e * ed;
        if (xObs[eOff + ed - 1] > 0.5) {
          emask[e] = 1;
          active++;
          const hOff = e * Dm;
          for (let m = 0; m < Dm; m++) {
            let acc = ent.b_ent[m];
            const row = m * ed;
            for (let d = 0; d < ed; d++) acc += ent.W_ent[row + d] * xObs[eOff + d];
            entH[hOff + m] = acc * sigmoid(acc);
          }
        } else {
          emask[e] = 0;
        }
      }

      // Optional Masked Entity-to-Entity Multi-Head Self-Attention + Residual (E_1 = E_0 + MHSA(E_0))
      if (ent.selfAttn && active > 0) {
        const saQkv = this._entSaQkv;
        const saCtx = this._entSaCtx;
        for (let e = 0; e < K; e++) {
          if (!emask[e]) continue;
          const hOff = e * Dm;
          const qkvOff = e * (3 * Dm);
          for (let m = 0; m < 3 * Dm; m++) {
            let acc = ent.b_sa_qkv[m];
            const row = m * Dm;
            for (let d = 0; d < Dm; d++) acc += ent.W_sa_qkv[row + d] * entH[hOff + d];
            saQkv[qkvOff + m] = acc;
          }
        }
        for (let q = 0; q < K; q++) {
          if (!emask[q]) continue;
          const qBase = q * (3 * Dm);
          const cBase = q * Dm;
          for (let hd = 0; hd < nH; hd++) {
            const c0 = hd * dh;
            let maxS = -1e30;
            for (let k = 0; k < K; k++) {
              if (emask[k]) {
                const kBase = k * (3 * Dm) + Dm + c0;
                let dot = 0.0;
                for (let j = 0; j < dh; j++) dot += saQkv[qBase + c0 + j] * saQkv[kBase + j];
                const s = dot * invSqrtDh;
                scores[k] = s;
                if (s > maxS) maxS = s;
              } else {
                scores[k] = -1e30;
              }
            }
            let sumE = 0.0;
            for (let k = 0; k < K; k++) {
              if (emask[k]) {
                const w = Math.exp(scores[k] - maxS);
                attn[k] = w;
                sumE += w;
              } else {
                attn[k] = 0.0;
              }
            }
            const invS = 1.0 / Math.max(sumE, 1e-20);
            for (let k = 0; k < K; k++) attn[k] *= invS;
            for (let j = 0; j < dh; j++) {
              let cv = 0.0;
              for (let k = 0; k < K; k++) {
                if (emask[k]) cv += attn[k] * saQkv[k * (3 * Dm) + 2 * Dm + c0 + j];
              }
              saCtx[cBase + c0 + j] = cv;
            }
          }
        }
        for (let e = 0; e < K; e++) {
          if (!emask[e]) continue;
          const hOff = e * Dm;
          for (let m = 0; m < Dm; m++) {
            let acc = ent.b_sa_out[m];
            const row = m * Dm;
            for (let d = 0; d < Dm; d++) acc += ent.W_sa_out[row + d] * saCtx[hOff + d];
            entH[hOff + m] += acc;
          }
        }
      }

      for (let e = 0; e < K; e++) {
        if (!emask[e]) continue;
        const hOff = e * Dm;
        const kvOff = e * (2 * Dm);
        for (let m = 0; m < 2 * Dm; m++) {
          let acc = ent.b_kv[m];
          const row = m * Dm;
          for (let d = 0; d < Dm; d++) acc += ent.W_kv[row + d] * entH[hOff + d];
          kvBuf[kvOff + m] = acc;
        }
      }

      const invCnt = active > 0 ? 1.0 / active : 0.0;
      for (let hd = 0; hd < nH; hd++) {
        const c0 = hd * dh;
        let maxS = -1e30;
        for (let e = 0; e < K; e++) {
          if (emask[e]) {
            const kOff = e * (2 * Dm) + c0;
            let dot = 0.0;
            for (let j = 0; j < dh; j++) dot += qBuf[c0 + j] * kvBuf[kOff + j];
            const s = dot * invSqrtDh;
            scores[e] = s;
            if (s > maxS) maxS = s;
          } else {
            scores[e] = -1e30;
          }
        }
        if (active > 0) {
          let sumE = 0.0;
          for (let e = 0; e < K; e++) {
            if (emask[e]) {
              const w = Math.exp(scores[e] - maxS);
              attn[e] = w;
              sumE += w;
            } else {
              attn[e] = 0.0;
            }
          }
          const invS = 1.0 / Math.max(sumE, 1e-20);
          for (let e = 0; e < K; e++) attn[e] *= invS;
        } else {
          for (let e = 0; e < K; e++) attn[e] = 0.0;
        }

        for (let j = 0; j < dh; j++) {
          let ctxV = 0.0;
          let poolV = 0.0;
          for (let e = 0; e < K; e++) {
            if (emask[e]) {
              ctxV += attn[e] * kvBuf[e * (2 * Dm) + Dm + c0 + j];
              poolV += entH[e * Dm + c0 + j];
            }
          }
          this._encIn[ego + c0 + j] = ctxV;
          this._encIn[ego + Dm + c0 + j] = poolV * invCnt;
        }
      }
      encVec = this._encIn;
    }

    // 3. Encoder: SiLU(W_enc @ encVec + b_enc)
    let xIn = this._xA;
    let xOut = this._xB;
    const W_enc = this.W_enc;
    const b_enc = this.b_enc;
    for (let h = 0; h < H; h++) {
      let acc = b_enc[h];
      const row = h * E;
      for (let d = 0; d < E; d++) acc += W_enc[row + d] * encVec[d];
      xIn[h] = acc * sigmoid(acc);
    }

    // 4. Stacked blocks (MLP SiLU or Fused [MinGRU + Highway])
    const proj = this._proj;
    const threeH = 3 * H;
    for (let l = 0; l < L; l++) {
      const { W_blk, b_blk } = this.layers[l];
      if (this.archType === ARCH_MLP) {
        for (let h = 0; h < H; h++) {
          let acc = b_blk[h];
          const row = h * H;
          for (let k = 0; k < H; k++) acc += W_blk[row + k] * xIn[k];
          xOut[h] = acc * sigmoid(acc);
        }
      } else {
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
      }
      const tmp = xIn; xIn = xOut; xOut = tmp;
    }

    // 5. Actor & Critic heads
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
    if (this.useSymlog) value = symexp(value);

    // 6. Decode action (with optional Action Masking or Tanh Squashing)
    if (this.actionType === ACT_CONTINUOUS || this.actionType === ACT_CONTINUOUS_TANH) {
      const K = this.actionBranches;
      const squashed = this.actionType === ACT_CONTINUOUS_TANH;
      const actions = new Float32Array(K);
      for (let d = 0; d < K; d++) {
        let preA = head[d];
        if (!deterministic) {
          const ls = clamp(this.logStd[d], -4.0, 1.5);
          preA += Math.exp(ls) * randn(rng);
        }
        actions[d] = squashed ? Math.tanh(clamp(preA, -5.0, 5.0)) : preA;
      }
      return { action: actions, actions, mean: head.slice(), value };
    }

    const K = this.actionBranches;
    const actions = new Int32Array(K);
    let off = 0;
    for (let br = 0; br < K; br++) {
      const bs = this.branchSizes[br];
      let anyLegal = false;
      if (mask) {
        for (let a = 0; a < bs; a++) {
          if (mask[off + a]) { anyLegal = true; break; }
        }
      }
      const applyMask = Boolean(mask) && anyLegal;
      let maxL = -Infinity;
      let best = 0;
      for (let a = 0; a < bs; a++) {
        if (applyMask && !mask[off + a]) continue;
        if (head[off + a] > maxL) {
          maxL = head[off + a];
          best = a;
        }
      }
      if (deterministic) {
        actions[br] = best;
      } else {
        let sumE = 0.0;
        for (let a = 0; a < bs; a++) {
          if (!applyMask || mask[off + a]) sumE += Math.exp(head[off + a] - maxL);
        }
        const u = rng() * sumE;
        let cdf = 0.0;
        let chosen = best;
        for (let a = 0; a < bs; a++) {
          if (applyMask && !mask[off + a]) continue;
          cdf += Math.exp(head[off + a] - maxL);
          if (u < cdf) { chosen = a; break; }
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
