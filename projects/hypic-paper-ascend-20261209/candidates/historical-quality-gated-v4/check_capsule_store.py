"""Cache ownership/eviction controls; no model, task scoring, or device needed."""

from types import SimpleNamespace

from ascend_prefill_plan import segment_digest
from vllm_capsule_store import CapsuleStore, capsule_storage_bytes


def body(ids):
    ids = tuple(ids)
    return SimpleNamespace(ids=ids, digest=segment_digest(ids))


def expect_rejection(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("invalid ownership or body was accepted")


def main():
    a, b, c = (body([n, n + 1, n + 2]) for n in (10, 20, 30))
    pool = CapsuleStore(2, 200)
    assert pool.commit(pool.plan(a, 80)) and pool.commit(pool.plan(b, 80))
    retained = pool.lookup(a.digest, a.ids)
    pool.touch([a.digest])
    plan = pool.plan(c, 90)
    assert plan.victims == (b.digest,)
    assert pool.commit(plan) and pool.resident_bytes == 170
    assert pool.lookup(b.digest, b.ids) is None and retained is a
    before = tuple(pool.entries), pool.resident_bytes
    oversized = pool.plan(b, 201)
    assert not pool.commit(oversized) and (tuple(pool.entries), pool.resident_bytes) == before
    stale = pool.plan(b, 80)
    pool.touch([a.digest])
    expect_rejection(lambda: pool.commit(stale))
    expect_rejection(lambda: CapsuleStore(2, 200).commit(pool.plan(b, 80)))
    expect_rejection(lambda: pool.lookup(a.digest, c.ids))
    expect_rejection(lambda: pool.plan(SimpleNamespace(ids=c.ids, digest=a.digest), 80))
    replacement = body(a.ids)
    assert pool.commit(pool.plan(replacement, 40)) and pool.resident_bytes == 130
    assert pool.lookup(a.digest, a.ids) is replacement and retained is a

    class Storage:
        def __init__(self, pointer, size):
            self.pointer, self.size = pointer, size

        def data_ptr(self):
            return self.pointer

        def nbytes(self):
            return self.size

    class TensorView:
        device = "npu:0"

        def __init__(self, storage):
            self.storage = storage

        def untyped_storage(self):
            return self.storage

    shared, other = Storage(1000, 100), Storage(2000, 40)
    capsule = SimpleNamespace(fa={0: SimpleNamespace(keys=TensorView(shared), values=TensorView(other))},
                              gdn={1: SimpleNamespace(transition=TensorView(shared), zero_end=TensorView(other),
                                                       conv_tail=TensorView(shared))})
    assert capsule_storage_bytes(capsule) == 140
    print({"exact_body_identity": True, "lru_and_byte_bound": True,
           "oversized_no_mutation": True, "stale_foreign_publication_rejected": True,
           "retained_consumer_lifetime": True, "backing_storage_deduplicated": True})


if __name__ == "__main__":
    main()
