# Exact CPU challenger

The six C sources here are derived from the existing local MetalPuffer revision
`4ab252af0f919161a65938949ba0d90431fb90c9` in `bench/verification`.
The separate build consumes the frozen reference runtime, policy objects,
upstream source and sampler. The default worker reuses the policy within a
single invocation and refills each retired lane with its global game ID.
It returns 1,024 ordered five-integer records to the original CSV writer.
The launcher still writes and hashes the compressed game file before it stops
the clock.

The check build compares every step to the reference recurrent state, encoder,
projection, logits, action, observation, reward, environment state and log.
MetalSwarm additionally checks sampled actions and supports controlled multiples
of four lanes. A mismatch invalidates the scorer. The independent frozen
`evaluate.py --crosscheck` is still required on each export. A historical
speedup is not an acceptance result.
