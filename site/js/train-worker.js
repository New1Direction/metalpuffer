// Trains some of the 512 policies. The page starts a few of these, each with its own share.
let w, first = 0, count = 0;

const report = () => {
  const score = new Float32Array(count), wins = new Float32Array(count);
  for (let i = 0; i < count; ++i) { score[i] = w.expect(i); wins[i] = w.won(); }
  postMessage({kind: 'scores', first, score, wins, decisions: w.decisions(0)}, [score.buffer, wins.buffer]);
};

onmessage = async ({data}) => {
  if (data.kind === 'start') {
    w ??= (await WebAssembly.instantiate(await data.module, {})).exports;
    ({first, count} = data);
    if (!w.create(count, data.seed+first, 1000000)) throw new Error('Not enough memory to train');
    report();
  } else if (data.kind === 'train') {
    for (let i = 0; i < data.rollouts; ++i) w.train(0, count);
    report();
  } else if (data.kind === 'game') {
    // The last finished game of one policy, as positions: 4*((y-1)*6+x-1)+direction.
    const i = data.policy-first, n = w.trailLength(i);
    postMessage({kind: 'game', policy: data.policy, trail: new Uint8Array(w.memory.buffer, w.trail(i), n).slice()});
  }
};
