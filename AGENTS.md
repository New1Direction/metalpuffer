# Instructions for coding agents

- Read [BENCHMARK_RULES.md](BENCHMARK_RULES.md) before you add or change any
  public number. It covers the README, RELEASE.md, docs, posts and charts.
- A number that fails a gate stays in `bench/`. Say which gate it failed.
- Run `python3 bench/reproduce/check_public.py` after editing the README,
  RELEASE.md or anything in `docs/`. It must pass.
- Files under `bench/learning/`, `bench/head_to_head/` and
  `bench/verification/evidence/` are locked by checksums. Do not edit them.
  Put new work in a new folder.
- Get the owner's approval before you push, merge or publish.
