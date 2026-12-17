"""Plan a text-only, single-request HYPIC prefill against an Ascend FA page table.

The worker supplies its acquired private kernel-page row and verified public
cache hits. This module owns no device memory and does not commit scheduler state.
"""

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence, Tuple, Union


PAGE_SIZE = 128
CONV_HISTORY = 3  # Qwen3.6 Conv4
TP_SIZE = 4
_INT32_MAX = (1 << 31) - 1


def _validate_ids(ids):
    if not ids or any(type(token) is not int or not 0 <= token <= _INT32_MAX for token in ids):
        raise ValueError("expected nonempty signed-int32-range token IDs")


def segment_digest(ids: Sequence[int]) -> str:
    """Hash the exact isolated segment token IDs in original token order."""
    ids = tuple(ids)
    _validate_ids(ids)
    return _digest(ids)


def _digest(ids):
    payload = json.dumps(ids, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


@dataclass(frozen=True)
class CacheProvenance:
    model_revision: str
    tokenizer_sha256: str
    image_sha256: str
    producer_sha256: str
    tp_rank: int

    def __post_init__(self):
        if not isinstance(self.model_revision, str) or not self.model_revision.strip():
            raise ValueError("model revision is required")
        if not all(_sha256(value) for value in (
            self.tokenizer_sha256, self.image_sha256, self.producer_sha256
        )):
            raise ValueError("tokenizer, image and producer require SHA-256 digests")
        if type(self.tp_rank) is not int or not 0 <= self.tp_rank < TP_SIZE:
            raise ValueError("rank must belong to Qwen3.6 TP4")


@dataclass(frozen=True)
class SegmentHit:
    start: int
    end: int
    seam: int
    segment_sha256: str
    provenance: CacheProvenance


@dataclass(frozen=True)
class ComputeSpan:
    logical_start: int
    logical_end: int
    packed_start: int
    packed_end: int

    def last_visible_key(self, packed_index: int) -> int:
        """Right-aligned causal FIA exposes keys [0, result] for this row."""
        if not self.packed_start <= packed_index < self.packed_end:
            raise IndexError("packed query row is outside this FIA span")
        return self.logical_end - (self.packed_end - packed_index)


@dataclass(frozen=True)
class ReuseBody:
    hit: SegmentHit
    destination_slots: Tuple[int, ...]

    @property
    def local_range(self) -> range:
        """Read only the body from segment-local K/V; leave the seam to compute."""
        return range(self.hit.seam, self.hit.end - self.hit.start)

    @property
    def rotation_delta(self) -> int:
        """The public entry was built with segment start at position zero."""
        return self.hit.start


@dataclass(frozen=True)
class PrefillPlan:
    provenance: CacheProvenance
    sequence_length: int
    input_ids: Tuple[int, ...]
    positions: Tuple[int, ...]
    slot_mapping: Tuple[int, ...]
    page_table: Tuple[int, ...]
    steps: Tuple[Union[ComputeSpan, ReuseBody], ...]

    @property
    def fia_spans(self) -> Tuple[ComputeSpan, ...]:
        return tuple(step for step in self.steps if isinstance(step, ComputeSpan))

    @property
    def text_mrope_positions(self) -> Tuple[Tuple[int, ...], ...]:
        """Text positions are identical on the temporal, height and width axes."""
        return (self.positions,) * 3

    @property
    def logits_index(self) -> int:
        return len(self.input_ids) - 1

    def fia_metadata(self) -> dict:
        """TND paged FIA metadata for the packed query tensor.

        For each span, the row's KV length is its logical end. The query rows
        are the suffix of that prefix, enabling the native sparse-mode-3
        right-aligned causal mask. The caller supplies the device mask template
        and writes both relocated and fresh K/V before invoking FIA.
        """
        spans = self.fia_spans
        return {
            "input_layout": "TND",
            "sparse_mode": 3,
            "block_size": PAGE_SIZE,
            "block_table": (self.page_table,) * len(spans),
            "actual_seq_lengths": tuple(span.packed_end for span in spans),
            "actual_seq_lengths_kv": tuple(span.logical_end for span in spans),
        }


def build_prefill_plan(
    prompt_ids: Sequence[int],
    hits: Sequence[SegmentHit],
    private_block_table: Sequence[int],
    *,
    num_kernel_pages: int,
    provenance: CacheProvenance,
    cached_prefix_end: int = 0,
) -> PrefillPlan:
    """Build the GDN steps and FA metadata from actual 128-token kernel pages.

    Pass the worker FA row after expansion to 128-token pages, not scheduler
    block IDs for 1536-token hybrid groups. Used pages must already belong to
    this request. A nonzero cached_prefix_end describes a previously validated
    native prefix, whose slots must have private write ownership wherever any
    later span shares its page. GDN consumes steps in order, preserving the
    worker's running state and Conv4 tail across each boundary.
    """
    tokens = tuple(prompt_ids)
    _validate_ids(tokens)
    n = len(tokens)
    if not isinstance(provenance, CacheProvenance):
        raise ValueError("invalid active TP4 cache provenance")
    if type(cached_prefix_end) is not int or not 0 <= cached_prefix_end < n:
        raise ValueError("prefill must execute at least the last prompt token")
    if type(num_kernel_pages) is not int or not 0 < num_kernel_pages <= (_INT32_MAX + 1) // PAGE_SIZE:
        raise ValueError("invalid physical page pool size")
    required_pages = (n + PAGE_SIZE - 1) // PAGE_SIZE
    pages = tuple(private_block_table[:required_pages])
    if len(pages) != required_pages or any(
        type(page) is not int or not 0 <= page < num_kernel_pages for page in pages
    ):
        raise ValueError("the worker page row does not cover the full logical prompt")
    if len(set(pages)) != len(pages):
        raise ValueError("the request page row aliases a physical page")

    slots = tuple(pages[position // PAGE_SIZE] * PAGE_SIZE + position % PAGE_SIZE for position in range(n))
    steps = []
    positions = []
    cursor = cached_prefix_end

    def compute_through(end):
        packed_start = len(positions)
        positions.extend(range(cursor, end))
        steps.append(ComputeSpan(cursor, end, packed_start, len(positions)))

    for hit in hits:
        if not isinstance(hit, SegmentHit) or hit.provenance != provenance:
            raise ValueError("cache entry provenance differs from the active worker")
        if (type(hit.start) is not int or type(hit.end) is not int or type(hit.seam) is not int
                or not max(1, cursor) <= hit.start < hit.end < n
                or not CONV_HISTORY <= hit.seam < hit.end - hit.start):
            raise ValueError("hits must be ordered interior segments with a Conv4 seam and reusable body")
        if _digest(tokens[hit.start:hit.end]) != hit.segment_sha256:
            raise ValueError("cache entry does not match the actual segment token IDs")
        body_start = hit.start + hit.seam
        compute_through(body_start)
        steps.append(ReuseBody(hit, slots[body_start:hit.end]))
        cursor = hit.end

    compute_through(n)
    return PrefillPlan(provenance, n, tuple(tokens[pos] for pos in positions), tuple(positions),
                       tuple(slots[pos] for pos in positions), pages, tuple(steps))
