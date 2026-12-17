"""Worker-local public HYPIC capsules with atomic bounded LRU publication."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import re

from .plan import segment_digest


@dataclass(frozen=True)
class Publication:
    owner: object
    generation: int
    payload: object
    size: int
    victims: tuple
    admitted: bool
    signature: str


def capsule_storage_bytes(capsule):
    """Count owned backing storage once, including oversized tensor views."""
    tensors = [tensor for body in capsule.fa.values() for tensor in (body.keys, body.values)]
    tensors += [tensor for body in capsule.gdn.values()
                for tensor in (body.transition, body.zero_end, body.conv_tail)]
    tensors.extend(getattr(capsule, "hidden", ()))
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        pointer = storage.data_ptr()
        if type(size) is not int or size <= 0 or type(pointer) is not int or pointer <= 0:
            raise ValueError("a public capsule must own nonempty tensor storage")
        key = str(tensor.device), pointer
        if key in storages and storages[key] != size:
            raise ValueError("aliased capsule storage reports inconsistent ownership")
        storages[key] = size
    return sum(storages.values())


class CapsuleStore:
    def __init__(self, max_entries, max_bytes):
        if (type(max_entries) is not int or not 1 <= max_entries <= 16
                or type(max_bytes) is not int or max_bytes <= 0):
            raise ValueError("public cache needs a positive byte budget and one to sixteen entries")
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.resident_bytes = 0
        self.generation = 0
        self.entries = OrderedDict()

    def lookup(self, digest, ids):
        item = self.entries.get(digest)
        if item is None:
            return None
        payload, _size = item
        if payload.digest != digest or payload.ids != tuple(ids):
            raise ValueError("public cache digest does not identify the exact requested token body")
        return payload

    def touch(self, digests):
        for digest in dict.fromkeys(digests):
            if digest not in self.entries:
                raise ValueError("cannot touch a capsule that was not admitted")
            if digest != next(reversed(self.entries)):
                self.entries.move_to_end(digest)
                self.generation += 1

    def plan(self, payload, size):
        digest, ids = payload.digest, payload.ids
        if (not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None
                or not isinstance(ids, tuple) or not ids or segment_digest(ids) != digest
                or type(size) is not int or size <= 0):
            raise ValueError("publication lacks an exact body identity and owned-storage size")
        if digest in self.entries and self.entries[digest][0].ids != ids:
            raise ValueError("a cache key cannot replace a different token body")
        admitted = size <= self.max_bytes
        victims = []
        count = len(self.entries) + (digest not in self.entries)
        total = self.resident_bytes - (self.entries[digest][1] if digest in self.entries else 0) + size
        if admitted:
            for key, (_old, old_size) in self.entries.items():
                if count <= self.max_entries and total <= self.max_bytes:
                    break
                if key != digest:
                    victims.append(key)
                    count -= 1
                    total -= old_size
            if count > self.max_entries or total > self.max_bytes:
                raise RuntimeError("bounded public cache could not construct its eviction plan")
        identity = {"entries": [(key, value[1]) for key, value in self.entries.items()],
                    "digest": digest, "size": size, "victims": victims, "admitted": admitted,
                    "max_entries": self.max_entries, "max_bytes": self.max_bytes}
        signature = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        return Publication(self, self.generation, payload, size, tuple(victims), admitted, signature)

    def commit(self, publication):
        if (publication.owner is not self or publication.generation != self.generation
                or self.plan(publication.payload, publication.size) != publication):
            raise RuntimeError("public capsule publication no longer owns its original cache state")
        if not publication.admitted:
            return False
        for digest in publication.victims:
            self.resident_bytes -= self.entries.pop(digest)[1]
        old = self.entries.pop(publication.payload.digest, None)
        if old is not None:
            self.resident_bytes -= old[1]
        self.entries[publication.payload.digest] = publication.payload, publication.size
        self.resident_bytes += publication.size
        self.generation += 1
        return True
