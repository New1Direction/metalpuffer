# Native MiniGrid

This is a new cross-compiled C++ and Metal implementation of the game
semantics, level distributions and rendering primitives in
[Farama MiniGrid](https://github.com/Farama-Foundation/Minigrid/tree/08893dfd47d358fe3395bd4fd3009bb40694828f)
by Maxime Chevalier-Boisvert and contributors. See
[the citation](https://github.com/Farama-Foundation/Minigrid/blob/08893dfd47d358fe3395bd4fd3009bb40694828f/CITATION.cff)
and [the upstream BibTeX entries](../../bench/learners/REFERENCES.bib).
The Python project lists the MIT license in its [packaging metadata](https://github.com/Farama-Foundation/Minigrid/blob/08893dfd47d358fe3395bd4fd3009bb40694828f/pyproject.toml)
and ships an [incomplete Apache license file](licenses/Minigrid-source-LICENSE.txt)
at this revision. The native
implementation uses no upstream Python runtime or image assets. Refer
to the [MIT terms](../../LICENSE) and the [complete Apache license](licenses/Apache-2.0.txt).
The independent reference tests use a separate, pinned checkout.

`random.h` implements the integer seeding algorithm, PCG64 and bounded
draws studied in NumPy 2.5.5 with a portable two-word 128-bit state
and explicit multiply-high for MSL. The original implementations are
credited in the [PCG](licenses/PCG.txt), [SeedSequence](licenses/SeedSequence.txt)
and [NumPy](licenses/NumPy.txt) notices. The atlas in `rgb.h` is generated
from primitives with 3x supersampling and uses no stored image data.

[NAVIX](https://github.com/epignatelli/navix/tree/d69e51506e2753d37eadcb46970d55710eeed4f0)
is the reference for batching an entire learning algorithm over seeds.
See its [notice](licenses/NAVIX.txt), [copyright statement](licenses/NAVIX-COPYRIGHT.txt)
and [license](licenses/Apache-2.0.txt).
For the exact supported registrations, fidelity tests and scope see
[the experiment notes](../../bench/learners/ENVIRONMENTS.md).
