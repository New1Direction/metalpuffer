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

**From a photographed head:** the fine detail of the skin, meaning pores, lip
creases, blotches and stubble. It comes from Lee Perry-Smith's scan (credit
below), fitted to Google's average head. His eyebrows, beard, moles and overall
colouring were taken out, so nobody here looks like him.

**Ours:** the rest. GNM has no skin, hair or clothes. [`gnm.metal`](gnm.metal)
draws the skin tones, eyes, shirts and light. [`hair.hpp`](hair.hpp) grows nine
hairstyles, strand by strand, and drapes them over the head and shoulders.

## Limits

- Heads and shoulders only.
- Everyone shares the same pores and creases, in their own skin tone.
- Hair swings with the head but does not bump into the shoulders as it moves.
- Needs an Apple silicon Mac whose GPU supports ray tracing in Metal. Tested on
  one Mac, a MacBook Air M3.
- The first start takes a few seconds longer, to grow the hair. It is kept in
  `data/hair.bin` (61 MB).

## Credits

GNM is © Google LLC, under the [Apache License 2.0](https://github.com/google/GNM/blob/main/LICENSE).
It is downloaded, not included in this repository.

The images in [`skin/`](skin) are adapted from "Infinite, 3D Head Scan" by
[Lee Perry-Smith](http://www.ir-ltd.net), based on a work at www.triplegangers.com,
under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Morgan McGuire and
Guedis Cardenas converted the original. Changes: moved to GNM's layout; brows,
beard, moles and skin tone removed; relief turned into slopes.

The film-like colours follow Troy Sobotka's AgX, in Benjamin Wrensch's short form.
