# pagedb — a local multi-version page database

A small, self-contained copy-on-write page store with **snapshot reads that
survive arbitrary page rewrites**, plus two competing history-retention
policies.  Pure Python, standard library only; the data really does live
on disk in a page file.

## The problem

A long query registers a snapshot and then scans for minutes while writers
rewrite pages underneath it.  It must keep observing the values that were
current when it started — never a newer one, and never a torn one.  But a
snapshot cannot be allowed to pin every stale page in the database forever
either.

This project implements the collaboration between three pieces of metadata:

| concept            | where it lives              | what it says                                  |
| ------------------ | --------------------------- | --------------------------------------------- |
| **read range**     | `_Reader` (registered in `snapshot()`) | `[0, upper]` epochs this reader may see, plus the **partitions** it declared |
| **page lifetime**  | each `_Version`'s `valid_from` / `valid_to` | which snapshot epochs can see the version     |
| **reclaim time**   | `_retained_versions()` per policy | which physical pages may be freed on commit  |

A commit allocates a monotonically increasing epoch.  Versions are immutable
`(value, valid_from, valid_to, physical_page)` records; `valid_to = None`
means current.  A reader bounded at epoch `E` sees a version iff
`valid_from <= E < valid_to`.  A later commit can only *close* older versions
(set their `valid_to`), which a reader bounded at `E` ignores — so what the
reader sees is frozen at registration time.

Verified on real bytes: every read goes through `_HeapFile.decode_page`, so
if reclamation ever freed a page a live reader can reach, the test suite sees
`StoreCorrupt` instead of a wrong-but-plausible value.

## Reader lifecycle

- `store.snapshot(partitions=[...])` — register a read range and pin its
  epoch.  Declared partitions are recorded *before* the reader can read,
  so the collector never frees history the reader may need.
- `snap.read(table, row)` — snapshot-consistent read.
- `snap.close()` / `release()` — normal end of scan.
- `store.force_close(reader_id)` — **force-close** a runaway reader; its
  pins stop counting immediately.  Idempotent.
- `PageStore(..., reader_timeout=N)` — **auto-timeout**: a reader whose
  pinned epoch falls more than `N` epochs behind the committed epoch is
  expired lazily on the next read / snapshot / sweep.  Reads then raise
  `ReaderExpired`.

Reading a partition the reader did not declare raises
`PartitionNotRegistered` rather than silently reading unretained history.

## Retention policies

Both policies always keep the **current** version of every row (future
readers need it).

- `GLOBAL` — *clean up to the globally oldest snapshot.*  One high-water mark
  = the oldest live reader's epoch.  Every version still open at that epoch
  is retained.  A single slow reader therefore pins the entire database's
  history from its epoch onward, including tables it never touches.

- `PARTITIONED` — *keep per partition.*  Each table is assigned a page-aligned
  partition (`partition_bits`).  A reader pins only the partitions it
  declared.  Per partition the high-water mark is the oldest epoch among live
  readers that declared it; a partition no one declared retains only current
  versions.  Churn in unread tables is reclaimed normally.

Statistics (`store.statistics()`) compact the file to a dense prefix and
truncate it, so `disk_bytes` is the real on-disk size and `live_bytes` is the
bytes of pages some live reader could still reach.

## Tests, demo, benchmark

```bash
python3 -m venv .venv && .venv/bin/pip install pytest

.venv/bin/python -m pytest tests/ -q          # unit + randomized fuzz
PYTHONPATH=. python3 demo/scenarios.py        # force-close + timeout walkthrough
PYTHONPATH=. python3 bench/benchmark.py       # global vs partitioned disk cost
```

`tests/test_fuzz.py` interleaves writers, snapshot opens, reads, force-closes
and timeouts across 24 seeds per policy, checking every live reader against
an oracle of the values current when it started.

Representative benchmark (one long reader scanning two of four tables while
all four tables churn 200 rounds):

```
policy       snapshot_ok  versions  retained  live_pages  disk_bytes  live_bytes
global       True         25728     25728     25728       105381912   105381888
partitioned  True         25728     12928     12928       52953112    52953088
```

Partitioned retains half the pages for the same reader while keeping the
snapshot correct.
