"""Opt-in observation of one actual eager silu_mul call inside a recorded host launch."""

from contextlib import contextmanager
from pathlib import Path
import sys
import threading
import time
from types import FunctionType, MethodType
from weakref import ref

from switch_graph import _read, check_silu_mul_site
from switch_trial import require


def _target(fn):
    owner = fn.__self__ if type(fn) is MethodType else None
    function = fn.__func__ if owner is not None else fn
    require(type(function) is FunctionType, "need a loaded Python function or bound method")
    path = Path(function.__code__.co_filename)
    actual = function.__globals__.get("__file__")
    require(
        type(actual) is str
        and path.suffix == ".py"
        and path.is_file()
        and path.resolve() == Path(actual).resolve(),
        "unbound Python source",
    )
    return function, owner, path.resolve()


def _mode(function, owner):
    # Keep optional torch imports out of disabled and replay-only code.
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

    require(_get_current_dispatch_mode() is None, "nested dispatch observation")
    silu = torch.ops.aten.silu.default
    multiply = torch.ops.aten.mul.Tensor
    functional = torch.nn.functional.silu
    require(type(functional) is FunctionType, "unsupported SiLU wrapper")
    code = function.__code__

    def signature(tensor):
        require(
            type(tensor) in (torch.Tensor, torch.nn.Parameter)
            and tensor.device.type != "meta"
            and tensor.layout == torch.strided,
            "need a concrete dense tensor",
        )
        shape = tuple(tensor.shape)
        require(
            1 <= len(shape) <= 5
            and all(type(n) is int and 0 < n <= 2**24 for n in shape)
            and tensor.dtype in (torch.float32, torch.float16, torch.bfloat16),
            "unsupported tensor signature",
        )
        return shape, str(tensor.dtype).split(".")[-1], tensor.device

    def caller(frame):
        require(
            frame is not None and frame.f_code is code and frame.f_globals is function.__globals__,
            "different runtime source owner",
        )
        if owner is not None:
            require(
                code.co_argcount and frame.f_locals.get(code.co_varnames[0]) is owner,
                "different bound object",
            )
        return id(frame), frame.f_lineno

    class Observe(TorchDispatchMode):
        pending = None
        row = None
        failed = False

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            # The dispatcher removes this mode while forwarding exactly one operation.
            if func is not silu and not (func is multiply and self.pending is not None):
                return func(*args, **(kwargs or {}))
            require(not self.failed, "earlier operator observation failed")
            self.failed = True
            if func is silu:
                stamp = time.perf_counter_ns()
                require(
                    self.pending is None and self.row is None and len(args) == 1 and not kwargs,
                    "missing or ambiguous gate activation",
                )
                frame = sys._getframe(1)
                require(frame.f_code is functional.__code__, "indirect SiLU call")
                site = caller(frame.f_back)
                spec = signature(args[0])
                value = func(*args)
                require(signature(value) == spec, "SiLU changed its signature")
                # Do not keep activations alive. A different tensor with the
                # same shape is insufficient to identify this product.
                self.pending = (site, spec, ref(value), stamp)
            else:
                site, spec, activated, stamp = self.pending
                require(
                    caller(sys._getframe(1)) == site
                    and len(args) == 2
                    and not kwargs
                    and activated() is args[0]
                    and signature(args[0]) == signature(args[1]) == spec,
                    "different product, operands, source frame or line",
                )
                value = func(*args)
                require(signature(value) == spec, "product changed its signature")
                self.row = dict(
                    label="silu_mul", line=site[1], shape=spec[0], dtype=spec[1], observed_ns=stamp
                )
                self.pending = None
            self.failed = False
            return value

    return Observe()


class SiteRecorder:
    """One group's optional, thread-local observation. All event IDs come from Recorder."""

    def __init__(self, recorder, *, enabled=False):
        require(type(enabled) is bool, "explicit observation switch required")
        self._recorder = recorder
        self._enabled = enabled
        self._lock = threading.Lock()
        self._sources = {}
        self._pending = set()
        self._rows = {}
        self._links = {}
        self._used = set()
        self._failed = False

    def prepare(self, fn, *, expected_sha256=None):
        """Optionally pin the reviewed source before entering the measured launch."""
        if not self._enabled:
            return None
        _, _, path = _target(fn)
        _, pin = _read(path)
        require(expected_sha256 is None or pin == expected_sha256, "different source digest")
        with self._lock:
            require(self._sources.setdefault(path, pin) == pin, "source changed within group")
        return pin

    @contextmanager
    def observe(self, launch, fn):
        """Wrap the actual invocation in the same thread, with no global hooks or replacements."""
        if not self._enabled:
            yield
            return
        self._recorder.assert_launch(launch)
        function, owner, path = _target(fn)
        with self._lock:
            require(
                not self._failed and launch not in self._rows and launch not in self._pending,
                "failed or repeated launch observation",
            )
            self._pending.add(launch)
            if path not in self._sources:
                self._sources[path] = _read(path)[1]
        try:
            mode = _mode(function, owner)
            with mode:
                yield
            self._recorder.assert_launch(launch)
            require(
                not mode.failed and mode.pending is None and mode.row is not None,
                "no complete silu_mul invocation",
            )
            with self._lock:
                self._rows[launch] = (path, mode.row)
                self._pending.remove(launch)
        except BaseException:
            with self._lock:
                self._failed = True
            raise

    def link(self, launch, devices):
        """Bind the call to opaque device handles registered by the owner after submission."""
        if not self._enabled:
            return
        require(type(devices) in (tuple, list), "explicit device handles required")
        refs = tuple(devices)
        with self._lock:
            require(
                not self._failed
                and type(launch) is object
                and launch in self._rows
                and launch not in self._links
                and refs
                and all(type(d) is object and d not in self._used for d in refs)
                and len(set(refs)) == len(refs),
                "missing or reused device associations",
            )
            self._links[launch] = refs
            self._used.update(refs)

    def _checked(self):
        # Parsing and rehashing happen outside the dispatch callback, once per site per snapshot.
        with self._lock:
            require(not self._failed and not self._pending, "failed or open observation")
            rows = sorted(self._rows.items(), key=lambda row: row[1][1]["observed_ns"])
            pins = self._sources.copy()
            links = self._links.copy()
        verified = set()
        for launch, (path, row) in rows:
            key = path, row["line"]
            if key not in verified:
                source, current = _read(path)
                require(current == pins[path], "runtime source changed")
                check_silu_mul_site(source, row["line"])
                verified.add(key)
            yield launch, links.get(launch), dict(row, sha256=pins[path], shape=list(row["shape"]))

    def observations(self):
        """Local call evidence only. No declared or inferred device work."""
        return [row for _, _, row in self._checked()]

    def export(self, host):
        """Require one sealed host launch and explicit, direct device bindings for each call."""
        if not self._enabled:
            return []
        require(
            type(host) is dict
            and type(host.get("host")) is list
            and type(host.get("device_deps")) is dict,
            "missing sealed host record",
        )
        spans = {s["id"]: s for s in host["host"]}
        require(len(spans) == len(host["host"]), "duplicate host id")
        launches = {name for name, row in spans.items() if row["kind"] == "launch"}
        result = []
        for launch, links, row in self._checked():
            require(links, "call without device associations")
            h = self._recorder.exported_id(launch)
            span = spans.get(h)
            require(
                span
                and span["kind"] == "launch"
                and span["start_ns"] <= row["observed_ns"] < span["end_ns"],
                "call outside its launch",
            )
            devices = [self._recorder.exported_id(d) for d in links]
            require(len({d.split("_", 1)[0] for d in devices}) == 1, "call crosses ranks")
            for d in devices:
                deps = host["device_deps"].get(d)
                require(
                    d.startswith("d")
                    and type(deps) is list
                    and [dep for dep in deps if dep in launches] == [h],
                    "device not uniquely bound to this launch",
                )
            result.append(dict(row, launch_id=h, device_ids=devices))
        return result
