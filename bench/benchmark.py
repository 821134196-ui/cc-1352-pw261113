"""Benchmark: global-oldest-snapshot vs per-partition retention.

Runs the same workload under both reclamation policies while one long reader
scans a single table, and reports retained pages, real on-disk bytes and the
number of post-registration rewrites the reader can still read correctly.
"""

from __future__ import annotations

import os
import tempfile

from pagedb import GLOBAL, PARTITIONED, PageStore


def run(policy: str, *, tmp: str, tables, page_size=4096, rewrite_rounds=200,
        hot_partitions=1):
    path = os.path.join(tmp, f"{policy}.db")
    store = PageStore(
        path,
        page_size=page_size,
        tables=tables,
        policy=policy,
        partition_bits=4,
        capacity=100_000,
    )
    names = [name for name, _ in tables]
    # Seed every table.
    for name in names:
        with store.begin_write() as txn:
            for row in range(store._tables[name]):
                txn.write(name, row, 0)

    # One long reader that only scans the first `hot_partitions` tables.
    hot = names[:hot_partitions]
    reader = store.snapshot(partitions=hot)
    # Values the reader must keep observing for every row it will read.
    expected = {n: [reader.read(n, r) for r in range(store._tables[n])]
                for n in hot}

    # Now churn *every* table, including cold ones the reader never touches.
    for round_ in range(1, rewrite_rounds + 1):
        with store.begin_write() as txn:
            for name in names:
                for row in range(store._tables[name]):
                    txn.write(name, row, round_)

    # Snapshot reads must still see the seed values.
    ok = all(reader.read(n, r) == expected[n][r]
             for n in hot for r in range(store._tables[n]))
    st = store.statistics()  # compacts and fsyncs: on-disk bytes are real
    result = dict(
        policy=policy,
        snapshot_ok=ok,
        disk_bytes=st.disk_bytes,
        live_bytes=st.live_bytes,
        live_pages=st.live_pages,
        versions=st.versions,
        retained=st.versions_retained,
        total_written=int(st.versions),
        file_size=os.path.getsize(path),
    )
    reader.close()
    store.close()
    return result


def main():
    tables = [("hot_a", 32), ("hot_b", 32), ("cold_a", 32), ("cold_b", 32)]
    with tempfile.TemporaryDirectory(prefix="pagedb-bench-") as tmp:
        global_ = run(GLOBAL, tmp=tmp, tables=tables, hot_partitions=2)
        parted = run(PARTITIONED, tmp=tmp, tables=tables, hot_partitions=2)

    rows = [
        ("policy", "snapshot_ok", "versions", "retained", "live_pages",
         "disk_bytes", "live_bytes"),
    ]
    for r in (global_, parted):
        rows.append((
            r["policy"], r["snapshot_ok"], r["versions"], r["retained"],
            r["live_pages"], r["disk_bytes"], r["live_bytes"],
        ))
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    for i, row in enumerate(rows):
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))
        if i == 0:
            print("-" * (sum(widths) + 2 * (len(widths) - 1)))

    print()
    ratio = parted["disk_bytes"] / global_["disk_bytes"]
    saved = global_["live_pages"] - parted["live_pages"]
    print(f"partitioned disk is {ratio:.2f}x of global; "
          f"{saved} fewer live pages retained for the same reader.")
    if not (global_["snapshot_ok"] and parted["snapshot_ok"]):
        raise SystemExit("snapshot correctness failed under one policy")


if __name__ == "__main__":
    main()
