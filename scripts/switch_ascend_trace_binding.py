"""One-shot observations of existing upstream forwards. No model or device imports."""

import hashlib
import inspect
import os
from pathlib import Path

import switch_ascend_probe_worker as rank


def code_pin():
    path = Path(__file__)
    raw = path.read_bytes() if path.is_file() else __loader__.get_data(__file__)
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


_ATTR = "_mst_trace_binding_v1"
_check = rank._check
_digest = rank._digest


def _resolve(model, spec):
    """Match the loaded bound method and bytes, never import an artifact from the review."""
    parts = spec["symbol"].split(".")
    _check(len(parts) == 2 and parts[1] == "forward", "unsupported upstream entry")
    found = []
    for module in model.modules():
        method = module.forward
        fn = getattr(method, "__func__", None)
        if fn is None or fn.__qualname__ != spec["symbol"]:
            continue
        path = Path(inspect.getfile(fn))
        _check(
            "forward" not in vars(module)
            and method.__self__ is module
            and fn is getattr(type(module), "forward")
            and fn.__code__.co_name == "forward"
            and not path.is_symlink()
            and path.name == spec["file"]
            and hashlib.sha256(path.read_bytes()).hexdigest() == spec["source_sha256"],
            "unreviewed active forward",
        )
        signature = inspect.signature(fn)
        expected = signature.bind(*([None] * spec["positional"]), **dict.fromkeys(spec["keywords"]))
        found.append((module, signature, set(expected.arguments)))
    _check(found, "no matching loaded upstream forward")
    return found


def _settings(worker, expected):
    live = rank._effective(worker)
    _check(
        _digest(rank.expected_settings(expected)) == _digest(live)
        and worker.vllm_config.model_config.enforce_eager is True,
        "adaptation settings changed",
    )


class _Binding:
    def __init__(self, worker, sample, binding, settings, steps):
        self.model = worker.model_runner.model
        self.sample = sample
        self.pin = _digest([binding["active"], binding["checks"]])
        self.steps = steps
        self.handles = []
        self.rows = []
        self.counts = {}
        self.settings = settings
        self.worker = worker
        self.plan = [("root", self.model, None, set())]
        _check(binding["checks"] and type(steps) is int and 2 <= steps <= 17, "bad binding")
        for name, check in sorted(binding["checks"].items()):
            if check["delivery"] == "configuration":
                cfg = dict(check["settings"], chunked_prefill=settings["chunked_prefill"])
                _check(_digest(cfg) == _digest(settings), "unbound configuration")
                continue
            _check(check["delivery"] == "upstream", "local changes need separate review")
            for role, spec in sorted(check["interfaces"].items()):
                for n, match in enumerate(_resolve(self.model, spec)):
                    self.plan.append((_digest([name, role, n]), *match))

    def install(self):
        for label, module, signature, required in self.plan:
            self.counts[label] = 0
            self.rows.append((module, module.forward, tuple(module._forward_pre_hooks.items())))
            self.handles.append(
                module.register_forward_pre_hook(
                    self._hook(label, signature, required), with_kwargs=True
                )
            )

    def _hook(self, label, signature, required):
        def hit(module, args, kwargs):
            _check(getattr(self.worker, _ATTR, None) is self, "foreign binding")
            if signature is None:
                _settings(self.worker, self.settings)
            else:
                called = signature.bind(module, *args, **kwargs)
                _check(required <= called.arguments.keys(), "different upstream arguments")
            self.counts[label] += 1

        return hit

    def close(self):
        clean = self.worker.model_runner.model is self.model
        for handle in reversed(self.handles):
            try:
                handle.remove()
            except Exception:
                clean = False
        seen = set()
        for module, method, previous in self.rows:
            # Multiple reviewed roles can share one physical module.
            clean &= module.forward == method
            if id(module) not in seen:
                clean &= tuple(module._forward_pre_hooks.items()) == previous
                seen.add(id(module))
        _check(clean, "failed to restore upstream instance")


def dispatch(worker, action, sample, binding, settings, steps):
    """Verify effective configuration and observe each bound forward during adapted runs."""
    wrapped = vars(worker).get("worker")
    if wrapped is not None and hasattr(wrapped, "model_runner"):
        worker = wrapped
    owned = getattr(worker, _ATTR, None)
    if action == "abort" and owned is None:
        return None
    if action == "install":
        _check(owned is None, "foreign binding already attached")
        _settings(worker, settings)
        owned = _Binding(worker, sample, binding, settings, steps)
        setattr(worker, _ATTR, owned)
        try:
            owned.install()
        except BaseException:
            owned.close()
            delattr(worker, _ATTR)
            raise
    elif action in ("release", "abort"):
        _check(isinstance(owned, _Binding) and owned.sample == sample, "foreign binding release")
        owned.close()
        delattr(worker, _ATTR)
        if action == "abort":
            return None
        _settings(worker, settings)
        _check(
            owned.steps == steps
            and owned.pin == _digest([binding["active"], binding["checks"]])
            and all(n == steps for n in owned.counts.values()),
            "incomplete upstream invocation evidence",
        )
    else:
        _check(action == "inspect" and owned is None, "unexpected or stale binding")
    return dict(
        **rank.identity(worker),
        sample_sha256=sample,
        pid=os.getpid(),
        worker_sha256=code_pin(),
        binding_sha256=owned.pin if owned else None,
        active=hasattr(worker, _ATTR),
        hits=dict(owned.counts) if owned else {},
    )
