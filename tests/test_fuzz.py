"""Randomized interleaving of readers, writers, force-closes and timeouts.

For each live reader we track an oracle of the values it must keep observing
(those current when it registered).  Every read is checked against the oracle,
so any premature reclamation of a page surfaces either as a wrong value or as
the store's own on-disk consistency check.

Readers may legitimately die of ``reader_timeout`` mid-workload; those are
expected and tracked alongside force-closed ones.
"""

import random
import tempfile

from pagedb import GLOBAL, PARTITIONED, PageStore, ReaderClosed
from pagedb import ReaderExpired


def workload(policy, seed, steps=400):
    rng = random.Random(seed)
    tables = [("t0", 6), ("t1", 6), ("t2", 6), ("t3", 6)]
    with tempfile.TemporaryDirectory() as tmp:
        store = PageStore(
            f"{tmp}/fuzz-{policy}.db",
            page_size=64,
            capacity=20000,
            tables=tables,
            policy=policy,
            partition_bits=2,
            reader_timeout=rng.choice([None, 4, 8]),
        )
        names = [n for n, _ in tables]

        for n in names:
            with store.begin_write() as txn:
                for r in range(store._tables[n]):
                    txn.write(n, r, 0)

        readers = []  # (snapshot, oracle {(table,row): value}, declared tables)
        closed = []

        def safe_read(snap, n, r, oracle):
            value = snap.read(n, r)
            assert value == oracle[(n, r)], "snapshot tore"
            return True

        for _ in range(steps):
            op = rng.random()
            if op < 0.45:
                with store.begin_write() as txn:
                    for _ in range(rng.randint(1, 3)):
                        n = rng.choice(names)
                        r = rng.randrange(store._tables[n])
                        txn.write(n, r, rng.randint(-10**6, 10**6))
            elif op < 0.65:
                declare = rng.sample(names, rng.randint(1, len(names)))
                snap = store.snapshot(partitions=declare)
                oracle = {
                    (n, r): store._read(snap.reader_id, n, r)
                    for n in declare
                    for r in range(store._tables[n])
                }
                readers.append((snap, oracle, set(declare)))
            elif op < 0.80 and readers:
                idx = rng.randrange(len(readers))
                snap, oracle, declare = readers[idx]
                n = rng.choice(sorted(declare))
                r = rng.randrange(store._tables[n])
                try:
                    safe_read(snap, n, r, oracle)
                except ReaderExpired:
                    closed.append(snap)
                    del readers[idx]
            elif op < 0.90 and readers:
                idx = rng.randrange(len(readers))
                snap, _, _ = readers[idx]
                store.force_close(snap.reader_id)
                closed.append(snap)
                del readers[idx]
            else:
                # Hitting reads on every live reader also exercises lazy
                # expiry sweeping; drop those that time out.
                survivors = []
                for snap, oracle, declare in readers:
                    n = rng.choice(sorted(declare))
                    r = rng.randrange(store._tables[n])
                    try:
                        safe_read(snap, n, r, oracle)
                        survivors.append((snap, oracle, declare))
                    except ReaderExpired:
                        closed.append(snap)
                readers = survivors

        for snap, _, _ in readers:
            store.force_close(snap.reader_id)
        st = store.statistics()
        assert st.live_bytes <= st.disk_bytes
        assert st.versions_retained >= 4 * 6  # every row keeps a current version
        assert st.versions_retained <= st.versions  # never retains more than exists
        # With no readers left, reclamation must collapse history to current
        # versions only; if this ever drifts upward, pages are being pinned
        # that no one can reach.
        assert st.versions_retained == 4 * 6, (policy, seed, st.versions_retained)
        store.close()


def test_fuzz_global():
    workload(GLOBAL, seed=1)


def test_fuzz_partitioned():
    for seed in (2, 3, 4, 5):
        workload(PARTITIONED, seed=seed)


if __name__ == "__main__":
    for policy in (GLOBAL, PARTITIONED):
        for seed in range(1, 8):
            workload(policy, seed)
            print(f"ok {policy} seed={seed}")
