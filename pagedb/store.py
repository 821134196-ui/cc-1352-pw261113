"""Core of the versioned page store.

Data model
----------
A database is a set of tables, each a flat array of rows.  The physical file is
an array of fixed-size *physical pages*.  Logical content is stored as
**immutable versions**: each write records a ``(value, valid_from, valid_to,
physical_page)`` record.  ``valid_from``/``valid_to`` are commit epochs, and a
version is visible to a snapshot ``s`` iff ``valid_from <= s < valid_to``
(``valid_to = None`` means "still current").  This is the classic MVCC
interval that every reader resolves against.

Snapshots and registered read ranges
------------------------------------
A commit allocates epoch ``e`` and makes its versions current.  ``snapshot()``
pins the latest committed epoch ``E`` and registers a read range with upper
bound ``E``.  Resolving a version with ``valid_from <= E`` cannot change after
registration: a later commit has ``valid_from = E+1 > E``, and may only *close*
older versions by setting ``valid_to``, which a reader bounded by ``E`` ignores.
A long query therefore keeps observing the values that were current when it
started, no matter how many page rewrites happen underneath it.

A read range also declares the **partitions** the reader may touch.  The
declaration happens at registration time, *before* any reclamation can run, so
the collector always knows to retain history that this reader may still need.
Reading an undeclared partition is an error rather than a silent tear, which
keeps the partitioned policy safe.

Reclamation
-----------
A physical page is *reachable* by a reader at epoch ``r`` if some version
visible at ``r`` lives on that page.  A page is reclaimable when no live read
range reaches it.  Exact per-reader reachability is expensive; both policies
compute a conservative high-water mark instead:

``GLOBAL``
    High-water mark = the globally oldest live reader's upper epoch.  Every
    version still open at that epoch is retained.  Cheap and correct, but one
    slow reader pins the whole database's history from its epoch onward --
    including tables it never reads.

``PARTITIONED``
    Every table is placed in a page-aligned partition.  Each reader only pins
    the partitions it declared.  Per partition, the high-water mark is the
    oldest upper epoch among live readers that declared it; partitions no live
    reader declared retain only their current versions.  A slow reader that
    scans one table therefore pins only that table's history, while churn in
    other tables is reclaimed normally.

Current versions always survive under both policies, since future readers
observe them.

Harassment handling
-------------------
Readers may be closed two ways.  ``force_close(reader_id)`` revokes a range
immediately.  ``reader_timeout`` auto-expires any reader whose pinned epoch has
fallen more than ``reader_timeout`` epochs behind the committed epoch.  Both
paths unregister the range so its pins count for nothing at the next
collection; subsequent reads raise :class:`ReaderClosed` /
:class:`ReaderExpired`.

Disk accounting
---------------
:meth:`PageStore.statistics` compacts the file unless told otherwise, moving
live pages into a dense prefix and truncating the tail.  ``disk_bytes`` is then
the real file size and ``live_bytes`` equals the bytes of pages any live reader
could still reach.  That makes it possible to test snapshot correctness and
actual on-disk cost in the same run.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

# --- reclamation policies -------------------------------------------------
GLOBAL = "global"
PARTITIONED = "partitioned"
POLICIES = (GLOBAL, PARTITIONED)

# Header: magic, page size, capacity, next epoch.  Small on purpose: the
# on-disk format only needs to survive the process, not a crash.
_MAGIC = b"PGDB0001"
_HEADER = struct.Struct("<8sIIQ")  # magic, page_size, capacity, next_epoch
_PAGE_BODY = struct.Struct("<I")  # payload length followed by payload

Epoch = int  # commit epochs are monotonically increasing integers


class StoreCorrupt(Exception):
    """Raised when metadata does not describe a consistent store."""


class ReaderClosed(Exception):
    """The reader's read range was closed; further reads are refused."""

    def __init__(self, reader_id: int):
        super().__init__(f"reader {reader_id} is closed")
        self.reader_id = reader_id


class ReaderExpired(ReaderClosed):
    """The reader's read range exceeded ``reader_timeout`` epochs."""


class PartitionNotRegistered(Exception):
    """A reader tried to touch a partition it did not declare up front."""


@dataclass(frozen=True)
class Bookkeeping:
    """Read-range registration as reported by :meth:`PageStore.reader_info`."""

    reader_id: int
    lower: int  # lowest epoch of interest (snapshots start at 0)
    upper: int  # highest epoch the reader may observe
    partitions: frozenset[int]
    closed: bool = False
    closed_reason: Optional[str] = None


@dataclass
class Statistics:
    """A point-in-time summary used by tests, ``explain`` and benchmarks."""

    committed_epoch: int = 0
    live_readers: int = 0
    oldest_reader: Optional[int] = None
    versions: int = 0
    versions_retained: int = 0
    physical_pages: int = 0
    live_pages: int = 0
    reclaimable_pages: int = 0
    disk_bytes: int = 0
    live_bytes: int = 0
    policy: str = GLOBAL
    reclaim_runs: int = 0
    pages_reclaimed: int = 0
    bytes_reclaimed: int = 0
    readers_closed: int = 0

    def as_dict(self) -> Dict[str, object]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class _Version:
    table: str
    row: int
    value: int
    valid_from: int
    valid_to: Optional[int]  # None means current
    page: int  # physical page holding the bytes

    def visible_at(self, epoch: int) -> bool:
        if self.valid_from > epoch:
            return False
        return self.valid_to is None or epoch < self.valid_to


@dataclass
class _Reader:
    rid: int
    upper: int
    partitions: frozenset[int]

    def bookkeeping(self, reason: Optional[str] = None) -> Bookkeeping:
        return Bookkeeping(
            reader_id=self.rid,
            lower=0,
            upper=self.upper,
            partitions=self.partitions,
            closed=reason is not None,
            closed_reason=reason,
        )


class Snapshot:
    """A pinned read range.  Use as a context manager to guarantee release."""

    __slots__ = ("_store", "_rid", "_upper", "_released")

    def __init__(self, store: "PageStore", rid: int, upper: int):
        self._store = store
        self._rid = rid
        self._upper = upper
        self._released = False

    @property
    def reader_id(self) -> int:
        return self._rid

    @property
    def epoch(self) -> int:
        """The highest commit this reader is allowed to observe."""
        self._store._check_reader(self._rid)
        return self._upper

    def read(self, table: str, row: int) -> int:
        return self._store._read(self._rid, table, row)

    def close(self) -> None:
        if not self._released:
            self._released = True
            self._store._release(self._rid)

    release = close  # spelling alias

    def __enter__(self) -> "Snapshot":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Snapshot reader={self._rid} epoch={self._upper}>"


class PageStore:
    """Fixed-capacity, copy-on-write, multi-version page file."""

    def __init__(
        self,
        path: str,
        *,
        page_size: int = 4096,
        capacity: int = 8192,
        tables: Iterable[tuple[str, int]] = (),
        policy: str = GLOBAL,
        partition_bits: int = 4,
        reader_timeout: Optional[int] = None,
    ):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r} (choose from {POLICIES})")
        if not 1 <= partition_bits <= 12:
            raise ValueError("partition_bits must be in 1..12")
        self.path = path
        self.page_size = page_size
        self.capacity = capacity
        self.policy = policy
        self.partition_bits = partition_bits
        self.reader_timeout = reader_timeout

        self._tables: Dict[str, int] = {}
        self._partition: Dict[str, int] = {}
        for i, (name, rows) in enumerate(tables):
            if rows < 1:
                raise ValueError(f"table {name!r} needs at least one row")
            if name in self._tables:
                raise ValueError(f"duplicate table {name!r}")
            self._tables[name] = rows
            self._partition[name] = i % (1 << partition_bits)
        self._all_partitions = frozenset(self._partition.values()) or frozenset()

        self._versions: list[_Version] = []
        self._by_row: Dict[tuple[str, int], list[_Version]] = {}
        self._epoch = 0

        self._readers: Dict[int, _Reader] = {}
        self._closed: Dict[int, str] = {}  # reader id -> close reason
        self._next_rid = 1

        self._free: list[int] = []
        self._next_page = 0
        self._heap = _HeapFile(path, page_size)
        self._write_header()

        self._stats = Statistics(policy=policy)
        self._collect()
    # -- public surface ----------------------------------------------------

    def _write_header(self) -> None:
        self._heap.write_header(
            _HEADER.pack(_MAGIC, self.page_size, self.capacity, self._epoch)
        )

    def partition_of(self, table: str) -> int:
        try:
            return self._partition[table]
        except KeyError:
            raise KeyError(f"unknown table {table!r}") from None

    def begin_write(self) -> "WriteTxn":
        return WriteTxn(self)

    def snapshot(self, partitions: Optional[Iterable[int | str]] = None) -> Snapshot:
        """Register a read range bounded by the latest commit.

        ``partitions`` declares what the reader may touch: either partition
        integers or table names.  The default declares every partition, which
        makes the reader as expensive as the global policy would be.  A long
        query that only scans a subset should declare that subset.
        """
        if partitions is None:
            declared = self._all_partitions
        else:
            declared = frozenset(self._resolve_partition(p) for p in partitions)
        rid = self._register_reader(declared)
        return Snapshot(self, rid, self._epoch)

    def _resolve_partition(self, p: int | str) -> int:
        if isinstance(p, str):
            return self.partition_of(p)
        if not 0 <= p < (1 << self.partition_bits):
            raise ValueError(f"partition {p} out of range")
        return p

    def _register_reader(self, partitions: frozenset[int]) -> int:
        self._sweep_expired()
        rid = self._next_rid
        self._next_rid += 1
        # upper = current epoch, captured before the reader becomes visible to
        # the collector, so no commit can slip in between.
        self._readers[rid] = _Reader(rid=rid, upper=self._epoch, partitions=partitions)
        return rid

    def force_close(self, reader_id: int) -> None:
        """Revoke a read range immediately; its pins stop counting.

        Idempotent for readers that already closed (by release or timeout):
        forcing a dead reader is a no-op, which lets supervisors clean up
        without racing lazy expiry.
        """
        if reader_id in self._closed:
            return
        reader = self._readers.pop(reader_id, None)
        if reader is None:
            raise KeyError(f"reader {reader_id} is not active")
        self._closed[reader_id] = "force-closed"
        self._stats.readers_closed += 1
        self._collect()

    def reader_info(self, reader_id: int) -> Bookkeeping:
        reason = self._closed.get(reader_id)
        if reason is not None:
            return Bookkeeping(
                reader_id=reader_id,
                lower=0,
                upper=-1,
                partitions=frozenset(),
                closed=True,
                closed_reason=reason,
            )
        reader = self._readers.get(reader_id)
        if reader is None:
            raise KeyError(reader_id)
        return reader.bookkeeping()

    def _check_reader(self, rid: int) -> _Reader:
        reason = self._closed.get(rid)
        if reason is not None:
            raise ReaderExpired(rid) if reason == "expired" else ReaderClosed(rid)
        reader = self._readers.get(rid)
        if reader is None:
            raise KeyError(rid)
        self._sweep_expired()
        if rid in self._closed:
            raise ReaderExpired(rid)
        return reader

    def _sweep_expired(self) -> None:
        """Close readers pinned more than ``reader_timeout`` epochs behind."""
        if self.reader_timeout is None:
            return
        cutoff = self._epoch - self.reader_timeout
        expired = 0
        for rid, reader in list(self._readers.items()):
            if reader.upper < cutoff:
                del self._readers[rid]
                self._closed[rid] = "expired"
                self._stats.readers_closed += 1
                expired += 1
        if expired:
            self._collect()

    def _release(self, rid: int) -> None:
        if self._readers.pop(rid, None) is not None:
            self._closed[rid] = "released"
        self._collect()

    # -- reads -------------------------------------------------------------

    def _read(self, rid: int, table: str, row: int) -> int:
        reader = self._check_reader(rid)
        try:
            nrows = self._tables[table]
        except KeyError:
            raise KeyError(f"unknown table {table!r}") from None
        if not 0 <= row < nrows:
            raise IndexError(f"row {row} out of range for {table!r}")
        part = self._partition[table]
        if part not in reader.partitions:
            raise PartitionNotRegistered(
                f"reader {rid} did not declare partition {part} (table {table!r})"
            )
        for v in self._by_row.get((table, row), ()):
            if v.visible_at(reader.upper):
                # Read the value from its physical page.  The page is retained
                # for this read range (that is what reclamation guarantees), so
                # the bytes must still be intact.  A mismatch means a page was
                # freed while a live reader could reach it -- the exact failure
                # the snapshot machinery is meant to prevent.
                stored = self._heap.decode_page(v.page)
                if stored != (v.table, v.row, v.value):
                    raise StoreCorrupt(
                        f"page {v.page} holds {stored!r}, expected "
                        f"{(v.table, v.row, v.value)!r}"
                    )
                return v.value
        raise StoreCorrupt(f"no visible version for {table!r} row {row}")

    # -- writes ------------------------------------------------------------

    def _commit(self, writes: list[tuple[str, int, int]]) -> int:
        """Apply one atomic commit; returns its epoch."""
        if not writes:
            return self._epoch
        for table, row, _ in writes:
            try:
                nrows = self._tables[table]
            except KeyError:
                raise KeyError(f"unknown table {table!r}") from None
            if not 0 <= row < nrows:
                raise IndexError(f"row {row} out of range for {table!r}")
        epoch = self._epoch + 1
        for table, row, value in writes:
            self._install(table, row, value, epoch)
        self._epoch = epoch
        self._write_header()
        self._collect()
        return epoch

    def _install(self, table: str, row: int, value: int, epoch: int) -> None:
        chain = self._by_row.setdefault((table, row), [])
        for v in chain:
            if v.valid_to is None:
                v.valid_to = epoch  # supersede the previously current version
        page = self._alloc_page()
        self._heap.write(page, table, row, value)
        v = _Version(
            table=table,
            row=row,
            value=value,
            valid_from=epoch,
            valid_to=None,
            page=page,
        )
        chain.append(v)
        self._versions.append(v)

    # -- physical pages ----------------------------------------------------

    def _alloc_page(self) -> int:
        if self._free:
            return self._free.pop()
        page = self._next_page
        if page >= self.capacity:
            raise MemoryError("page capacity exhausted; more readers than slots")
        self._next_page += 1
        return page

    # -- reclamation -------------------------------------------------------

    def _retained_versions(self) -> list[_Version]:
        """Versions a reclamation pass is allowed to keep.

        Retaining extra versions is safe; freeing one a live reader can observe
        is not.  A reader with upper bound ``E`` observes version ``v`` iff
        ``v.valid_from <= E < v.valid_to`` (``valid_to = None`` is open).  With
        a high-water mark ``M`` (the oldest reader in scope) we therefore
        retain every version still open at ``M`` -- ``valid_to is None`` or
        ``valid_to > M``.  Versions created after ``M`` count too, because they
        supersede the ones the reader sees and their retention is re-evaluated
        when they close.

        ``GLOBAL`` takes one ``M`` over all readers.  ``PARTITIONED`` takes one
        ``M`` per partition over only the readers that declared that partition;
        a partition no live reader declared keeps just current versions.  This
        is "clean up to the globally oldest snapshot" versus "keep the versions
        each partition still needs": GLOBAL over-retains when one slow reader
        scans a single table, because its mark reaches the whole database.
        """
        if not self._readers:
            # Nothing pinned: only the current version of each row is needed.
            return [v for v in self._versions if v.valid_to is None]
        if self.policy == GLOBAL:
            mark = min(r.upper for r in self._readers.values())
            return [v for v in self._versions if _open_at(v, mark)]
        pins = self._partition_pins()
        kept: list[_Version] = []
        for v in self._versions:
            if v.valid_to is None:
                kept.append(v)  # current: needed by future readers
                continue
            mark = pins.get(self._partition[v.table])
            if mark is not None and v.valid_to > mark:
                kept.append(v)
        return kept

    def _partition_pins(self) -> Dict[int, int]:
        """``partition -> min(upper)`` over live readers that declared it."""
        pins: Dict[int, int] = {}
        for reader in self._readers.values():
            for part in reader.partitions:
                pins[part] = min(pins.get(part, reader.upper), reader.upper)
        return pins

    def _collect(self) -> None:
        retained = self._retained_versions()
        live = {v.page for v in retained}
        new_free = [p for p in range(self._next_page) if p not in live]
        # Count pages that had been allocated and are newly dead.
        already = set(self._free)
        self._free = new_free
        newly = [p for p in new_free if p not in already]
        self._stats.reclaim_runs += 1
        self._stats.pages_reclaimed += len(newly)
        self._stats.bytes_reclaimed += len(newly) * self.page_size
        self._stats.versions_retained = len(retained)

    # -- inspection --------------------------------------------------------

    def statistics(self, *, compact: bool = True) -> Statistics:
        self._sweep_expired()
        self._collect()
        retained = self._retained_versions()
        reachable = {v.page for v in retained}
        stats = Statistics(
            committed_epoch=self._epoch,
            live_readers=len(self._readers),
            oldest_reader=min((r.upper for r in self._readers.values()), default=None),
            versions=len(self._versions),
            versions_retained=len(retained),
            physical_pages=self._next_page,
            live_pages=len(reachable),
            reclaimable_pages=self._next_page - len(reachable),
            policy=self.policy,
            reclaim_runs=self._stats.reclaim_runs,
            pages_reclaimed=self._stats.pages_reclaimed,
            bytes_reclaimed=self._stats.bytes_reclaimed,
            readers_closed=self._stats.readers_closed,
        )
        if compact:
            self.compact()
        stats.disk_bytes = self._heap.size()
        stats.live_bytes = stats.live_pages * self.page_size
        return stats

    def compact(self) -> None:
        """Move retained pages into a dense prefix and truncate the tail."""
        live = sorted({v.page for v in self._retained_versions()})
        if live == list(range(len(live))) and len(live) == self._next_page:
            self._heap.trim(self._next_page)
            return
        # Snapshot the bytes of every live page, then rewrite densely.
        blobs = [self._heap.read(page) for page in live]
        remap = {old: new for new, old in enumerate(live)}
        for v in self._versions:
            if v.page in remap:
                v.page = remap[v.page]
        for new, blob in enumerate(blobs):
            self._heap.write_raw(new, blob)
        self._next_page = len(live)
        self._free = []
        self._heap.trim(self._next_page)

    def explain(self) -> str:
        s = self.statistics()
        kind = "GLOBAL oldest-snapshot" if s.policy == GLOBAL else "PARTITIONED"
        lines = [
            f"policy={kind} epoch={s.committed_epoch} readers={s.live_readers}",
            f"versions={s.versions} retained={s.versions_retained}",
            f"pages live={s.live_pages} reclaimable={s.reclaimable_pages}",
            f"disk={s.disk_bytes}B live={s.live_bytes}B "
            f"(overhead={s.disk_bytes - s.live_bytes}B)",
            f"reclaim runs={s.reclaim_runs} pages freed={s.pages_reclaimed}",
        ]
        for rid, reader in self._readers.items():
            p = sorted(reader.partitions)
            lines.append(f"  reader {rid}: upper={reader.upper} partitions={p}")
        for rid, reason in self._closed.items():
            lines.append(f"  reader {rid}: closed ({reason})")
        return "\n".join(lines)

    def close(self) -> None:
        self._heap.close()

    def __enter__(self) -> "PageStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _open_at(version: _Version, mark: int) -> bool:
    """True if ``version`` is still needed by a reader bounded at ``mark``."""
    if version.valid_to is None:
        return True
    return version.valid_to > mark


class WriteTxn:
    """Accumulates writes applied together at one epoch."""

    __slots__ = ("_store", "_writes", "_done")

    def __init__(self, store: PageStore):
        self._store = store
        self._writes: list[tuple[str, int, int]] = []
        self._done = False

    def write(self, table: str, row: int, value: int) -> None:
        if self._done:
            raise RuntimeError("transaction already committed")
        self._writes.append((table, row, int(value)))

    def commit(self) -> int:
        if self._done:
            raise RuntimeError("transaction already committed")
        self._done = True
        return self._store._commit(self._writes)

    def __enter__(self) -> "WriteTxn":
        return self

    def __exit__(self, exc_type, *exc: object) -> None:
        if exc_type is None:
            self.commit()
        else:
            self._done = True


class _HeapFile:
    """Physical page file; live-set management is the store's job."""

    def __init__(self, path: str, page_size: int):
        self.path = path
        self.page_size = page_size
        self._fh = open(path, "w+b")
        self._header_size = _HEADER.size

    def write_header(self, header: bytes) -> None:
        self._fh.seek(0)
        self._fh.write(header)
        self._fh.flush()

    def _offset(self, page: int) -> int:
        return self._header_size + page * self.page_size

    def write(self, page: int, table: str, row: int, value: int) -> None:
        payload = f"{table}|{row}|{value}".encode()
        body = _PAGE_BODY.pack(len(payload)) + payload
        assert len(body) <= self.page_size
        self.write_raw(page, body.ljust(self.page_size, b"\0"))

    def write_raw(self, page: int, blob: bytes) -> None:
        assert len(blob) <= self.page_size
        self._fh.seek(self._offset(page))
        self._fh.write(blob.ljust(self.page_size, b"\0"))
        self._fh.flush()

    def read(self, page: int) -> bytes:
        self._fh.seek(self._offset(page))
        return self._fh.read(self.page_size)

    def decode_page(self, page: int) -> tuple[str, int, int]:
        blob = self.read(page)
        if len(blob) < _PAGE_BODY.size:
            raise StoreCorrupt(f"page {page} is truncated")
        (length,) = _PAGE_BODY.unpack_from(blob)
        if length == 0 or _PAGE_BODY.size + length > len(blob):
            raise StoreCorrupt(f"page {page} has invalid payload length {length}")
        payload = blob[_PAGE_BODY.size : _PAGE_BODY.size + length]
        table, row, value = payload.split(b"|")
        return table.decode(), int(row), int(value)

    def trim(self, page_count: int) -> None:
        self._fh.flush()
        target = self._header_size + page_count * self.page_size
        if os.path.getsize(self.path) > target:
            self._fh.truncate(target)
            self._fh.flush()

    def size(self) -> int:
        return os.path.getsize(self.path)

    def close(self) -> None:
        self._fh.close()
