"""Demo of the two reader-shutdown paths: force close and automatic timeout.

Run with ``PYTHONPATH=. python3 demo/scenarios.py``.
"""

import tempfile

from pagedb import PARTITIONED, PageStore, ReaderClosed, ReaderExpired


def banner(text):
    print(f"\n=== {text} ===")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        store = PageStore(
            f"{tmp}/demo.db",
            page_size=256,
            tables=[("users", 8), ("orders", 8)],
            policy=PARTITIONED,
            partition_bits=1,
        )

        for row in range(4):
            with store.begin_write() as txn:
                txn.write("users", row, row)
                txn.write("orders", row, 100 + row)

        banner("1. force close: a supervisor revokes a runaway reader")
        snap = store.snapshot(partitions=["users"])
        first = snap.read("users", 0)
        print(f"reader {snap.reader_id} pinned at epoch {snap.epoch}, "
              f"reads users[0]={first}")
        for c in range(1, 8):
            with store.begin_write() as txn:
                txn.write("users", 0, c)
                txn.write("orders", 0, c)
        print("after rewrites, snapshot still reads users[0]="
              f"{snap.read('users', 0)}")
        print("global-style cost of this reader would pin all history; "
              f"live pages with partitioned policy: "
              f"{store.statistics().live_pages}")
        store.force_close(snap.reader_id)
        print("forced close -> pages retained now: "
              f"{store.statistics().live_pages}")
        try:
            snap.read("users", 0)
        except ReaderClosed as e:
            print(f"post-close read refused: {e}")

        banner("2. automatic timeout: reader goes silent and is expired")
        short = PageStore(
            f"{tmp}/short.db",
            page_size=256,
            tables=[("users", 8), ("orders", 8)],
            policy=PARTITIONED,
            partition_bits=1,
            reader_timeout=3,
        )
        with short.begin_write() as txn:
            txn.write("users", 0, 1)
        snap2 = short.snapshot(partitions=["users"])
        print(f"reader {snap2.reader_id} pinned at epoch {snap2.epoch}, "
              f"timeout=3")
        for c in range(2, 7):
            with short.begin_write() as txn:
                txn.write("users", 0, c)
        info = short.reader_info(snap2.reader_id)
        print(f"reader info: closed={info.closed} reason={info.closed_reason}")
        try:
            snap2.read("users", 0)
        except ReaderExpired as e:
            print(f"post-timeout read refused: {e}")
        print(f"live pages after expiry: {short.statistics().live_pages}")
        short.close()

        banner("3. snapshot correctness vs on-disk bytes")
        big = PageStore(
            f"{tmp}/big.db",
            page_size=512,
            tables=[("users", 16), ("orders", 16)],
            policy=PARTITIONED,
            partition_bits=1,
        )
        with big.begin_write() as txn:
            for r in range(8):
                txn.write("users", r, 0)
                txn.write("orders", r, 0)
        live = big.snapshot(partitions=["users"])
        want = [live.read("users", r) for r in range(8)]
        for c in range(1, 40):
            with big.begin_write() as txn:
                for r in range(8):
                    txn.write("users", r, c)
                    txn.write("orders", r, c)
        got = [live.read("users", r) for r in range(8)]
        st = big.statistics()
        print(f"snapshot values unchanged: {got == want}")
        print(st)
        live.close()
        big.close()

        store.close()


if __name__ == "__main__":
    main()
