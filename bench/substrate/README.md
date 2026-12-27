# Shared FourRooms records

The private run history lives under the Git common directory in `metalsubstrate/ledger.jsonl`.
Worktrees of one clone share that history. A launch, failure or interrupted attempt remains recorded.
The public [seed reservations](reserved.json) list the ranges used or set aside before integration.
Only the first seed and count are exported. Keep the full history local because older launches include personal paths.

- [Machine checks](machine.py) take the build and both campaign locks together and check for a running trainer.
- [Seed claims](seeds.py) check the public ranges, the local history and numbers in files at local Git ref tips.
- [Run records](runs.py) capture the command, program digest, exit status, output digest and memory.
- [Quality rules](SHORTER.md) and [paired scoring](confirm.py) apply to the [earlier comparisons](RESULTS.md)
  and the [FourRooms replication](../fewer_decisions/REPLICATION.md).

Run these from the repository root with NumPy installed.

```sh
python3 bench/substrate/ledger.py check
python3 bench/substrate/seeds.py list
python3 -m unittest discover -s bench/substrate
```

## Limits

A new clone starts with an empty private history. A zero count of local copies in the ledger check
means it could only check the current chain. Unpublished runs in a different clone, seed values computed
at runtime and jobs outside these locks can escape detection. Use a single clone per Mac for training.
