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
| C | One of them copies your face, through the camera; C again to stop |
| P | Turns the photo look off and on, to compare |

## Your face on someone else

Press C, relax your face for a second, then talk, blink, wink, look around or
tilt your head. N learns your relaxed face again, R gives you a new person.

macOS asks for the camera the first time, and may ask again after a rebuild. The
video stays on this Mac: each picture is read, then dropped, and nothing is saved or
sent. The camera is off until you press C and goes off when you stop.

Apple's Vision framework finds 76 points on your face. [`face.hpp`](face.hpp)
works out which GNM expression and head turn explain them best, and learns what is
your face and what is only your expression as it goes. A small network
(`face/eyes.npz`), trained only on people from this demo, reads the eyelids and
where you look.

## The photo look

Whoever is up close is repainted every frame by a small network, so they look
photographed instead of drawn. It takes about 10 ms of a 22 ms frame on a MacBook
Air M3. The crowd is drawn without it.

A large open image model, [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B),
repainted 132 pictures of these people as photographs. That takes it about 40
seconds each, so a network of 3.3 million weights learned to make the same change
live. Each repainted picture was first brought back to the person's own skin tone,
because the large model tends to lighten people. Everyone in the training pictures is
from this demo. The weights are in `photo/look.bin`; [`photo.hpp`](photo.hpp) runs them.

## What is whose

**Google's:** the head shapes, expressions, joints and the samplers that pick
them. `make check GNM=path/to/google/GNM` compares this port with Google's
own code: over six faces, no point is more than 0.65 micrometres away.

**From a photographed head:** the fine detail of the skin, meaning pores, lip
creases, blotches and stubble. It comes from Lee Perry-Smith's scan (credit
below), fitted to Google's average head. His eyebrows, beard, moles and overall
colouring were taken out, so nobody here looks like him.

**From a Blender artist:** the hair. Daniel Bystedt combed the strands (credit
below). [`hair.hpp`](hair.hpp) fits them to GNM's head, cuts them into ten
styles and fills in more strands between his.

**Ours:** the rest. GNM has no skin colour, hair or clothes. [`gnm.metal`](gnm.metal)
draws the skin tones, eyes and light. At rest, lips are closed, lids sit where
they should, and necks and jaws are slimmer than a random sample's. Teeth
start from GNM's average set, smoothed, closed up and set back a little; each
person's differ slightly in length, angle and shade. Open smiles curve more than
a random sample's. The sweater is cut from GNM's body model and hung on it with a
small cloth simulation. Up close, the light and the soft background copy a portrait
lens, and pupils sit about 4 degrees outside the line of sight, as real ones do.
`make check` turns all of that off.

## Limits

- Heads and shoulders only.
- The photo look fades freckles, darkens some eyebrows, and can leave a faint pattern on
  the skin if you look very closely.
- Everyone shares the same pores and creases, in their own skin tone.
- Everyone's teeth are variations on one set, and everyone wears the same sweater.
- Ten hairstyles, so in a crowd you will see the same one twice.
- People far back have simpler hair and faces, and are slightly out of focus.
- Hair swings with the head but does not bump into the shoulders as it moves.
- Copying your face misses your tongue, softens smiles, and is only roughly right about
  where you look. Start with a relaxed face: a smile at the start is taken for your
  normal face.
- Needs an Apple silicon Mac whose GPU supports ray tracing in Metal. Tested on
  one Mac, a MacBook Air M3.
- The first start takes a few seconds longer, to grow the hair. It is kept in
  `data/hair.bin` (115 MB).

## Credits

GNM is © Google LLC, under the [Apache License 2.0](https://github.com/google/GNM/blob/main/LICENSE).
It is downloaded, not included in this repository.

The images in [`skin/`](skin) are adapted from "Infinite, 3D Head Scan" by
[Lee Perry-Smith](http://www.ir-ltd.net), based on a work at www.triplegangers.com,
under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Morgan McGuire and
Guedis Cardenas converted the original. Changes: moved to GNM's layout; brows,
beard, moles and skin tone removed; relief turned into slopes.

The strands in [`hair/`](hair) are adapted from
["Hair Styles"](https://www.blender.org/download/demo-files/#hair) by
[Daniel Bystedt](https://www.artstation.com/dbystedt), published by Blender under
CC BY-SA. Changes: fitted to GNM's head, resampled and rounded to 0.05 mm. They, and
the hair made from them, are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

`skin/shirt.npz` is cut from Google's GNM Body, under the Apache License 2.0.
Changes: arms lowered, surface moved outwards and draped as cloth, a collar added.

The photo look learned from pictures made with FLUX.2 klein 4B by Black Forest Labs, under
the Apache License 2.0. That model is not included.

The film-like colours follow Troy Sobotka's AgX, in Benjamin Wrensch's short form.
