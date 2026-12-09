"""Software replay-receipt contract controls; this does not execute an NPU."""

import json
from pathlib import Path
import tempfile

from validate_tp4_hypic import verify_native_graph_replays
from vllm_hypic_plugin import NATIVE_GRAPH_SHA256


def fixture(root, change=None):
    for rank in range(4):
        info = {"rank": rank, "physical_npu": rank + 2, "source_sha256": "a" * 64,
                "serving_pid": rank + 1000}
        rows = [{"event": "native_aclgraph_replay", "request_role": role, "rank": rank,
                 "serving_pid": rank + 1000, "physical_npu": rank + 2,
                 "source_sha256": "a" * 64, "native_graph_sha256": NATIVE_GRAPH_SHA256,
                 "runtime_mode": "FULL", "actual_rows": 3, "padded_rows": 4,
                 "graph_id": 100, "entry_output_ptr": 200, "returned_output_ptr": 200,
                 "request_ids": [f"{role}-{i}" for i in range(3)]} for role in ("native", "hypic")]
        if change:
            change(rank, info, rows)
        (root / f"worker-{rank}.json").write_text(json.dumps(info))
        (root / f"graph-replays-{rank}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def main():
    with tempfile.TemporaryDirectory(prefix="hypic-graph-receipt-control-") as temporary:
        root = Path(temporary).resolve()
        assert root.parent == Path(tempfile.gettempdir()).resolve()
        fixture(root)
        assert verify_native_graph_replays(root, "a" * 64, require_native=True)["verified"]
        mutations = {
            "capture_not_replay": lambda row: row.update(event="native_aclgraph_capture"),
            "foreign_pid": lambda row: row.update(serving_pid=9999),
            "wrong_output_storage": lambda row: row.update(returned_output_ptr=201),
            "foreign_source": lambda row: row.update(source_sha256="b" * 64),
            "invalid_active_ids": lambda row: row.update(request_ids=[[], "x", "y"]),
        }
        for mutation in mutations.values():
            fixture(root, lambda rank, info, rows: mutation(rows[1]) if rank == 2 else None)
            assert not verify_native_graph_replays(root, "a" * 64, require_native=True)["verified"]
        fixture(root, lambda rank, info, rows: rows.pop() if rank == 3 else None)
        assert not verify_native_graph_replays(root, "a" * 64, require_native=True)["verified"]
        fixture(root, lambda rank, info, rows: info.update(serving_pid=1000) if rank == 1 else None)
        assert not verify_native_graph_replays(root, "a" * 64, require_native=True)["verified"]
    print(json.dumps({"scope": "software_receipt_contract_only", "padded_active_rows": True,
                      "capture_foreign_pid_storage_source_ids_role_rejected": True,
                      "actual_npu_graph_gate": "not_run"}))


if __name__ == "__main__":
    main()
