"""S295. Observe every ADD intake including S292's cold, untagged path.

The S221 step index is the join key. Count dispatches independently. Read
the actual tail flag inside S292's call to the original engine step, before
its finally block clears the flag. Never infer activity from prefix hints.
"""
from functools import wraps
import json
import os
from pathlib import Path
from types import FunctionType


def engine_entry(advance):
    """Keep S292's decision and emit callback intact in a private closure."""
    cells = dict(zip(advance.__code__.co_freevars, advance.__closure__ or ()))
    if (advance.__code__.co_name != "advance" or set(cells) != {"step", "emit"}
            or cells["step"].cell_contents is not getattr(advance, "__wrapped__", None)):
        raise RuntimeError("expected the pinned S292 engine step")
    original = cells["step"].cell_contents

    @wraps(original)
    def observe(self):
        row = self._admission295
        row["active"] = bool(getattr(self, "_active289", False))
        return original(self)

    cells["step"] = (lambda: observe).__closure__[0]
    return FunctionType(advance.__code__, advance.__globals__, advance.__name__,
                        advance.__defaults__, tuple(cells[k] for k in advance.__code__.co_freevars))


def finish(engine, status):
    row = getattr(engine, "_admission295", None)
    engine._admission295 = None
    if row and row["adds"]:
        if status != "ok":
            row["status"] = status
        print(json.dumps(row, sort_keys=True), file=engine._file295)


def attach(cls, add, root):
    loop = cls.run_busy_loop
    if getattr(loop, "_observed295", False):
        return
    intake, dispatch = cls._process_input_queue, cls._handle_client_request
    if not getattr(loop, "_observed221", False) or not getattr(intake, "_hot292", False):
        raise RuntimeError("S295 requires S221 and S292")
    advance = cls._process_engine_step
    measured = engine_entry(advance)

    @wraps(loop)
    def run(self, *args, **kwargs):
        with (root / "phase295.jsonl").open("x", buffering=1) as sink:
            self._file295 = sink
            try:
                return loop(self, *args, **kwargs)
            finally:
                finish(self, "loop_exit_before_step")

    @wraps(dispatch)
    def count(self, kind, value):
        if kind == add:
            row = getattr(self, "_admission295", None)
            if row is not None:
                row["adds"] += 1
        return dispatch(self, kind, value)

    @wraps(intake)
    def poll(self):
        if getattr(self, "_admission295", None) is not None:
            finish(self, "next_poll_before_step")
        before = self._observer221.step
        row = self._admission295 = dict(pid=os.getpid(), step=before+1, adds=0,
                                        single_start=bool(getattr(self, "_single292", False)),
                                        single_end=None, tagged=False, active=None, status="ok")
        try:
            result = intake(self)
        except BaseException:
            finish(self, "intake_error")
            raise
        if not row["adds"]:
            self._admission295 = None
            return result
        row["single_end"] = bool(getattr(self, "_single292", False))
        if self._observer221.step != row["step"]:
            row["status"] = "observer_step_mismatch"
        return result

    @wraps(advance)
    def execute(self):
        row = getattr(self, "_admission295", None)
        if row is None:
            return advance(self)
        event = getattr(self, "_event292", None)
        if event is not None:
            row["tagged"] = event.get("step") == row["step"]
            if not row["tagged"]:
                row["status"] = "tag_step_mismatch"
        try:
            result = measured(self)
        except BaseException:
            finish(self, "engine_error")
            raise
        finish(self, "ok" if row["active"] is not None else "missing_engine_entry")
        return result

    run._observed295 = True
    cls.run_busy_loop = run
    cls._handle_client_request = count
    cls._process_input_queue = poll
    cls._process_engine_step = execute


def register():
    names = os.getenv("VLLM_PLUGINS", "").split(",")
    if "q295_phase" not in names:
        return
    if names[-3:] != ["q226_probe", "q292_hot", "q295_phase"]:
        raise RuntimeError("requires q226_probe,q292_hot,q295_phase")
    import q292_hot
    from vllm.v1.engine import core

    q292_hot.register()
    attach(core.EngineCoreProc, core.EngineCoreRequestType.ADD, Path(os.environ["Q226_TRACE"]).parent)
