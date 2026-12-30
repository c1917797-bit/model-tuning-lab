"""Single-host cooperative exclusion and append-only accounting, with no accelerator imports."""

from copy import deepcopy
import json
import os
from pathlib import Path
import stat
import time
import uuid

from switch_auto_workload import _publish
from switch_checkpoint import _unique
from switch_trial import digest, require
from switch_tuning import bound_sha


def _private(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and not path.is_symlink(), "invalid settlement directory")
    if os.name == "posix":
        require(
            info.st_uid == os.geteuid() and not info.st_mode & 0o077, "private lock root required"
        )
    else:
        require(not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT, "linked lock root")


def _flush(folder):
    if os.name == "posix":
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _clock(scope):
    info = time.get_clock_info("perf_counter")
    require(info.monotonic and not info.adjustable, "need a steady execution clock")
    identity = Path("/proc/sys/kernel/random/boot_id")
    if scope == "ascend":
        require(identity.is_file(), "production lease requires the host boot clock")
    boot = identity.read_text().strip() if identity.is_file() else "cpu-test"
    return digest([boot, info.implementation, "perf_counter_ns"])


def _check(grant, pin):
    require(
        pin == digest(grant)
        and grant.keys()
        == set(
            "schema allocation_sha256 hardware_sha256 review_sha256 resources limit_ns expires_unix_ns scope".split()
        )
        and grant["schema"] == "switch-ascend-grant/v1"
        and grant["scope"] in ("ascend", "cpu_test")
        and all(
            bound_sha(grant[k]) for k in ("allocation_sha256", "hardware_sha256", "review_sha256")
        )
        and type(grant["resources"]) is list
        and grant["resources"]
        and all(type(i) is int and i >= 0 for i in grant["resources"])
        and len(set(grant["resources"])) == len(grant["resources"])
        and all(
            type(grant[k]) is int and 0 < grant[k] < 2**63 for k in ("limit_ns", "expires_unix_ns")
        ),
        "unbound resource grant",
    )


class Meter:
    """One trusted allocator per job. A stale exclusive marker needs independent reconciliation."""

    def __init__(self, root, *, grant, grant_sha256):
        _check(grant, grant_sha256)
        self.grant, self.pin = deepcopy(grant), grant_sha256
        self.clock_sha256 = _clock(grant["scope"])
        self.pid = os.getpid()
        self.root = Path(root).absolute()
        _private(self.root)
        self.folder = self.root / grant["allocation_sha256"]
        self.folder.mkdir(mode=0o700, exist_ok=True)
        _private(self.folder)
        self.head = self.active = None
        self.state = dict(closed=[], sections=[])
        self.index = 0
        self._refresh()

    def _refresh(self):
        require(
            os.getpid() == self.pid and digest(self.grant) == self.pin,
            "different owner or allocation",
        )
        _private(self.root)
        _private(self.folder)
        paths = sorted(p for p in self.folder.iterdir() if not p.name.startswith(".pending-"))
        require(self.index <= len(paths), "missing allocation history")
        previous = None
        for i, path in enumerate(paths):
            require(
                path.name == f"{i:08d}.json" and path.is_file() and not path.is_symlink(),
                "foreign allocation record",
            )
            row = json.loads(path.read_bytes(), object_pairs_hook=_unique)
            pin = row.pop("sha256")
            require(
                digest(row) == pin
                and row["previous"] == previous
                and row["grant"] == self.pin
                and row["clock"] == self.clock_sha256,
                "changed allocation, clock or charge",
            )
            if i + 1 == self.index:
                require(self.head == pin, "changed previous settlement")
            previous = pin
        if paths:
            self.head, self.index, self.state = previous, len(paths), row["state"]
        require(
            not self.state.get("quarantined"), "interrupted lease needs independent reconciliation"
        )

    def _save(self):
        self.head = _publish(
            self.folder,
            self.index,
            dict(previous=self.head, grant=self.pin, clock=self.clock_sha256, state=self.state),
        )
        self.index += 1
        _flush(self.folder)

    def report(self):
        closed = self.state["closed"]
        sums = {}
        for record in closed:
            row = record["lease"]
            amount = (row["end_ns"] - row["start_ns"]) * row["devices"]
            sums[record["purpose"]] = sums.get(record["purpose"], 0) + amount
        spent = sum(sums.values())
        return dict(
            scope=self.grant["scope"],
            clock_sha256=self.clock_sha256,
            allocation_sha256=self.grant["allocation_sha256"],
            settled_card_ns=spent,
            overrun_card_ns=max(0, spent - self.grant["limit_ns"]),
            by_purpose_card_ns=sums,
            settlements=len(closed),
            head_sha256=self.head,
            pending=self.active is not None
            or bool(self.state.get("quarantined"))
            or (self.root / (self.grant["allocation_sha256"] + ".busy")).exists(),
        )

    def guard(self):
        require(
            os.getpid() == self.pid
            and digest(self.grant) == self.pin
            and not self.state.get("quarantined"),
            "not the grant owner",
        )
        spent = self.report()["settled_card_ns"]
        if self.active:
            self._owned()
            spent += (time.perf_counter_ns() - self.active["start_ns"]) * len(
                self.grant["resources"]
            )
        require(
            time.time_ns() < self.grant["expires_unix_ns"] and spent < self.grant["limit_ns"],
            "grant expired or exhausted",
        )

    def _owned(self):
        require(
            os.getpid() == self.pid
            and self.active
            and self.active["pid"] == self.pid
            and digest(self.grant) == self.pin,
            "missing lease owner",
        )
        for path in self.markers:
            require(
                not path.is_symlink() and path.read_bytes() == self.token, "lost resource ownership"
            )

    def begin(self, purpose, request):
        require(self.active is None, "unclosed lease")
        self._refresh()
        self.guard()
        issued = dict(
            pid=self.pid,
            grant_sha256=self.pin,
            purpose=purpose,
            request_sha256=digest(request),
            nonce=uuid.uuid4().hex,
            start_ns=time.perf_counter_ns(),
        )
        token = json.dumps(issued, sort_keys=True).encode()
        created = []
        try:
            # One marker per physical resource, shared even across distinct plans or card lists.
            keys = [
                self.grant["allocation_sha256"],
                *(f"resource-{i}" for i in sorted(self.grant["resources"])),
            ]
            for key in keys:
                path = self.root / (key + ".busy")
                with path.open("xb") as file:
                    created.append(path)
                    file.write(token)
                    file.flush()
                    os.fsync(file.fileno())
            _flush(self.root)
            head = self.head
            self._refresh()
            require(head == self.head, "allocation changed during admission")
        except BaseException:
            for path in reversed(created):
                if not path.is_symlink() and path.read_bytes() == token:
                    path.unlink()
            raise
        self.active, self.markers, self.token = issued, created, token
        self.guard()
        return digest(self.active)

    def finish(self, evidence, *, commit=None):
        """Close even over budget. Any subsequent admission will observe the full charge."""
        self._owned()
        now = time.perf_counter_ns()
        require(now > self.active["start_ns"] and bound_sha(evidence), "missing release evidence")
        pin = digest(self.active)
        lease = dict(
            lease_sha256=pin,
            release_sha256=digest([pin, evidence, now]),
            clock_sha256=self.clock_sha256,
            hardware_sha256=self.grant["hardware_sha256"],
            devices=len(self.grant["resources"]),
            start_ns=self.active["start_ns"],
            end_ns=now,
        )
        record = dict(
            purpose=self.active["purpose"],
            owner=deepcopy(self.active),
            proof_sha256=evidence,
            lease=lease,
        )
        if commit is not None:
            commit(deepcopy(lease))
        self.state["closed"].append(record)
        self._save()
        self._owned()
        for path in reversed(self.markers):
            path.unlink()
        _flush(self.root)
        self.active = None
        return lease

    def abort(self):
        # No observed resource release. Preserve the markers and start time for review.
        if self.active and not self.state.get("quarantined"):
            self._owned()
            self.state["quarantined"] = dict(self.active, noticed_ns=time.perf_counter_ns())
            self._save()

    def assert_released(self):
        """Check the durable head after a cycle without claiming deployment readiness."""
        self._refresh()
        report = self.report()
        require(
            not report["pending"] and not report["overrun_card_ns"],
            "unsettled or over-budget cycle",
        )
        return report
