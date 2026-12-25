# 1,000 people who don't exist

![A crowd of synthetic people, and one of them up close](people.jpg)

Google's [GNM Head](https://github.com/google/GNM) running natively on Metal.
Every face is a random sample from the model, animated and lit live.

```
make people        # from the checkout root
```

The first run downloads 57 MB from Google and checks it.

| | |
|---|---|
| Move the cursor | They look at it |
| Click a face | That person comes forward; click again or Esc to send them back |
| Space | Everyone smiles |
| 1 to 9 | Other expressions |
| R | Everyone becomes someone else |

## What is whose

**Google's:** the head shapes, expressions, joints and the samplers that pick
them. `make check GNM=path/to/google/GNM` compares this port with Google's
own code: over six faces, no point is more than 0.65 micrometres away.

**Ours:** everything else. GNM has no skin, hair or clothes, so the skin, eyes,
hair, shirts and light here are drawn by [`gnm.metal`](gnm.metal). They are
not part of Google's model and do not come from photographs.

## Limits

- Heads and shoulders only.
- Short hair and curls. No long hair.
- Needs an Apple silicon Mac whose GPU supports ray tracing in Metal. Tested on
  one Mac, a MacBook Air M3: 60 frames a second in a 1200 × 750 window.

GNM is © Google LLC, under the [Apache License 2.0](https://github.com/google/GNM/blob/main/LICENSE).
It is downloaded, not included in this repository.
