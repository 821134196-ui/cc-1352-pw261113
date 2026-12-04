"""A small local copy-on-write page database with multi-version snapshot reads.

The module exposes :class:`PageStore`, a fixed-capacity page file in which every
write creates a new physical page (copy-on-write) and links it into the
versioned page table.  Readers pin a *read range* (a snapshot of commit epochs)
and always resolve pages against that range, so a long query never observes a
value that was overwritten after it started.

Physical bytes are reclaimed once no live reader can still reach them.  The
reclamation high-water mark is computed in one of two modes:

``GLOBAL``
    Keep every version needed by the globally oldest live reader.  Cheap and
    correct, but one slow reader pins the whole database's history.

``PARTITIONED``
    Every table lives in its own 2**P page-aligned partition.  A reader only
    pins versions inside partitions it has actually read; partitions it never
    touched are free to reclaim up to the next reader of that partition.  A
    slow reader therefore pins only the slices of history it needs.

Readers that misbehave are handled two ways: they may be *force closed*
(their range is revoked immediately; subsequent reads raise
:class:`ReaderClosed`) or they are *expired* automatically once their read
range is older than ``reader_timeout`` epochs.
"""

from .store import (
    Epoch,
    GLOBAL,
    PARTITIONED,
    PageStore,
    PartitionNotRegistered,
    ReaderClosed,
    ReaderExpired,
    StoreCorrupt,
    Snapshot,
    Statistics,
)

__all__ = [
    "Epoch",
    "GLOBAL",
    "PARTITIONED",
    "PageStore",
    "PartitionNotRegistered",
    "ReaderClosed",
    "ReaderExpired",
    "StoreCorrupt",
    "Snapshot",
    "Statistics",
]
