import os
import tempfile
import unittest

from pagedb import (
    GLOBAL,
    PARTITIONED,
    PageStore,
    PartitionNotRegistered,
    ReaderClosed,
    ReaderExpired,
    StoreCorrupt,
)


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.mkdtemp(prefix="pagedb-test-")
        self._stores = []

    def tearDown(self):
        for s in self._stores:
            try:
                s.close()
            except Exception:
                pass
        for name in os.listdir(self._dir):
            os.unlink(os.path.join(self._dir, name))
        os.rmdir(self._dir)

    def make(self, name="store.db", **kw):
        path = os.path.join(self._dir, name)
        kw.setdefault("tables", [("users", 64), ("orders", 64)])
        kw.setdefault("page_size", 128)
        kw.setdefault("capacity", 4096)
        store = PageStore(path, **kw)
        self._stores.append(store)
        return store

    def write(self, store, table, row, value):
        with store.begin_write() as txn:
            txn.write(table, row, value)


class SnapshotIsolationTests(StoreTestCase):
    def test_long_reader_does_not_see_new_values(self):
        store = self.make()
        for i in range(8):
            self.write(store, "users", i, i)
        snap = store.snapshot(partitions=["users"])
        before = [snap.read("users", i) for i in range(8)]
        self.assertEqual(before, list(range(8)))

        for i in range(8):
            self.write(store, "users", i, i + 1000)
        after = [snap.read("users", i) for i in range(8)]
        self.assertEqual(after, before)  # old values still visible

        fresh = store.snapshot(partitions=["users"])
        self.assertEqual([fresh.read("users", i) for i in range(8)],
                         [i + 1000 for i in range(8)])
        fresh.close()
        snap.close()

    def test_reader_survives_repeated_rewrites_and_compaction(self):
        store = self.make()
        self.write(store, "users", 3, 7)
        snap = store.snapshot(partitions=["users"])
        for round_ in range(20):
            self.write(store, "users", 3, 1000 + round_)
            self.assertEqual(snap.read("users", 3), 7)
            # Compaction must not free a page reachable by the reader.
            store.statistics()
        self.assertEqual(snap.read("users", 3), 7)
        snap.close()

    def test_snapshot_epoch_is_stable(self):
        store = self.make()
        snap = store.snapshot(partitions=["users"])
        e = snap.epoch
        self.write(store, "users", 0, 1)
        self.assertEqual(snap.epoch, e)
        snap.close()

    def test_undeclared_partition_is_refused(self):
        store = self.make(policy=PARTITIONED, partition_bits=1,
                          tables=[("users", 8), ("orders", 8)])
        self.write(store, "users", 0, 1)
        self.write(store, "orders", 0, 2)
        snap = store.snapshot(partitions=["users"])
        with self.assertRaises(PartitionNotRegistered):
            snap.read("orders", 0)
        snap.close()


class ReclamationTests(StoreTestCase):
    def _populate_history(self, store, table, rows=4, commits=10):
        for c in range(commits):
            with store.begin_write() as txn:
                for r in range(rows):
                    txn.write(table, r, c * 100 + r)

    def test_no_reader_keeps_only_current(self):
        store = self.make()
        self._populate_history(store, "users", rows=4, commits=10)
        st = store.statistics()
        self.assertEqual(st.versions, 40)
        self.assertEqual(st.versions_retained, 4)  # one current per row
        self.assertEqual(st.live_pages, 4)
        self.assertLess(st.disk_bytes, 40 * store.page_size)

    def test_global_policy_pins_undeclared_tables_history(self):
        store = self.make(policy=GLOBAL)
        self._populate_history(store, "users", rows=4, commits=5)
        self._populate_history(store, "orders", rows=4, commits=5)  # epoch 10
        snap = store.snapshot(partitions=["users"])  # reader at epoch 10
        # Churn orders after the reader started.  The global high-water mark
        # is the reader's epoch, so *every* order version is kept for this
        # reader -- including versions it can never observe, because the mark
        # is database-wide rather than per reader.
        self._populate_history(store, "orders", rows=4, commits=10)  # 11..20
        retained_orders = [v for v in store._retained_versions()
                           if v.table == "orders"]
        # The reader's epoch is 10; order versions still open at epoch 10 (the
        # one written in commit 5) plus every version written at 11..20 are
        # kept -- 1 + 10 commits' worth = 44 versions.  Older order history
        # (commits 1..4) is safely reclaimable, but far more is pinned than
        # the reader's declared partition (users) actually needs.
        self.assertEqual(len(retained_orders), 44)
        snap.close()

    def test_partitioned_policy_frees_untouched_tables_history(self):
        kw = dict(tables=[("users", 8), ("orders", 8)], partition_bits=1)
        store = self.make(policy=PARTITIONED, **kw)
        self.assertEqual(store.partition_of("users"), 0)
        self.assertEqual(store.partition_of("orders"), 1)

        self._populate_history(store, "users", rows=4, commits=5)  # epoch 5
        snap = store.snapshot(partitions=["users"])  # only scans users
        # Rewrite orders many times; the reader never touches partition 1.
        self._populate_history(store, "orders", rows=4, commits=20)

        retained = store._retained_versions()
        retained_orders = [v for v in retained if v.table == "orders"]
        # Only the current order versions survive; all historical ones are
        # reclaimed because no live reader declared partition 1.
        self.assertEqual(len(retained_orders), 4)
        # Users keeps what the reader needs: the version current at its epoch.
        retained_users = [v for v in retained if v.table == "users"]
        self.assertEqual(len(retained_users), 4)
        snap.close()

    def test_global_vs_partitioned_disk_cost(self):
        results = {}
        for policy in (GLOBAL, PARTITIONED):
            store = self.make(name=f"{policy}.db", policy=policy,
                              partition_bits=1,
                              tables=[("users", 16), ("orders", 16)])
            for r in range(4):
                self.write(store, "users", r, 0)
                self.write(store, "orders", r, 0)
            snap = store.snapshot(partitions=["users"])
            for c in range(1, 30):
                with store.begin_write() as txn:
                    for r in range(4):
                        txn.write("users", r, c)
                        txn.write("orders", r, c + 10000)
            results[policy] = store.statistics()
            snap.close()
            self._stores.append(store)
        # Partitioned keeps substantially fewer pages because the slow reader
        # only pins the users partition.
        self.assertLess(results[PARTITIONED].live_pages,
                        results[GLOBAL].live_pages)


class ReaderLifecycleTests(StoreTestCase):
    def test_force_close_revokes_reads(self):
        store = self.make()
        self.write(store, "users", 0, 1)
        snap = store.snapshot(partitions=["users"])
        rid = snap.reader_id
        self.assertEqual(snap.read("users", 0), 1)
        store.force_close(rid)
        with self.assertRaises(ReaderClosed):
            snap.read("users", 0)
        info = store.reader_info(rid)
        self.assertTrue(info.closed)
        self.assertEqual(info.closed_reason, "force-closed")
        snap.close()  # releasing an already-closed reader is a no-op

    def test_force_close_frees_pinned_history(self):
        store = self.make()
        for c in range(5):
            self.write(store, "users", 0, c)
        snap = store.snapshot(partitions=["users"])
        # Advance history after the reader exists so the reader pins it.
        for c in range(5, 10):
            self.write(store, "users", 0, c)
        self.assertGreater(store.statistics().versions_retained, 1)
        store.force_close(snap.reader_id)
        self.assertEqual(store.statistics().versions_retained, 1)

    def test_auto_timeout_expires_reader(self):
        store = self.make(reader_timeout=3)
        self.write(store, "users", 0, 1)
        snap = store.snapshot(partitions=["users"])
        # Advance the committed epoch past the timeout window.
        for c in range(2, 6):
            self.write(store, "users", 0, c)
        with self.assertRaises(ReaderExpired):
            snap.read("users", 0)
        # Expiry released the pins, history is reclaimable.
        self.assertEqual(store.statistics().versions_retained, 1)

    def test_timeout_not_yet_reached(self):
        store = self.make(reader_timeout=5)
        self.write(store, "users", 0, 1)
        snap = store.snapshot(partitions=["users"])
        for c in range(2, 4):
            self.write(store, "users", 0, c)
        self.assertEqual(snap.read("users", 0), 1)  # still live, still 1
        snap.close()

    def test_expired_distinct_from_force_closed(self):
        store = self.make(reader_timeout=2)
        self.write(store, "users", 0, 1)
        snap = store.snapshot(partitions=["users"])
        for c in range(2, 5):
            self.write(store, "users", 0, c)
        with self.assertRaises(ReaderExpired) as ctx:
            snap.read("users", 0)
        self.assertIsInstance(ctx.exception, ReaderClosed)
        self.assertEqual(store.reader_info(snap.reader_id).closed_reason, "expired")


class PersistenceTests(StoreTestCase):
    def test_bytes_on_disk_match_statistics(self):
        store = self.make()
        for c in range(6):
            self.write(store, "users", 0, c)
        st = store.statistics()
        self.assertEqual(st.disk_bytes, os.path.getsize(store.path))
        self.assertGreaterEqual(st.disk_bytes, st.live_bytes)
        self.assertEqual(st.disk_bytes - st.live_bytes,
                         st.disk_bytes - st.live_pages * store.page_size)

    def test_compaction_preserves_reachable_pages(self):
        store = self.make()
        self.write(store, "users", 0, 42)
        snap = store.snapshot(partitions=["users"])
        for c in range(1, 10):
            self.write(store, "users", 0, c)
        self.assertEqual(snap.read("users", 0), 42)
        store.statistics()  # triggers compact under the pinned reader
        self.assertEqual(snap.read("users", 0), 42)
        snap.close()


if __name__ == "__main__":
    unittest.main()
