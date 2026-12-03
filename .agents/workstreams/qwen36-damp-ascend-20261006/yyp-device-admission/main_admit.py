#!/usr/bin/env python3
"""MAIN admission wrapper. The pinned native owner still runs all workloads."""
import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

CARDS=(2,3,4,5)
BOOT=Path("/proc/sys/kernel/random/boot_id")
STAGE=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\Z")
CLEANUP_AND_OWNER_SETUP=120
OWNER_LEASE_MIN=195
POLL=0.25


class Admission(Exception):
    def __init__(self,status,reason):
        super().__init__(reason)
        self.status=status


def boottime():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def pinned(config,name):
    ref=config[name]
    path=Path(ref["path"]).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ref["sha256"]:
        raise Admission(78,f"pinned {name} has changed")
    return path


def flock(path,kind,blocking=False):
    handle=path.open("a+b")
    try:
        fcntl.flock(handle,kind if blocking else kind|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


def json_new(path,data):
    with path.open("x") as stream:
        json.dump(data,stream,sort_keys=True,allow_nan=False)
        stream.write("\n")


def json_replace(path,data):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as stream:
        tmp=Path(stream.name)
        json.dump(data,stream,sort_keys=True,allow_nan=False)
        stream.write("\n")
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


class Scheduler:
    def __init__(self,configuration):
        self.config=json.loads(configuration.read_text())
        self.lease=json.loads(pinned(self.config,"window").read_text())
        self.native_group=Path(self.config["native_group_lock"])
        self.control=Path(self.config["scheduler_state"])
        self.claim_path=self.control/"tp4.json"
        self.claim_lock=self.control/"tp4.lock"
        self.tp4_owner=pinned(self.config,"tp4_owner")
        self.single_owner=pinned(self.config,"single_owner")
        self.boot=BOOT.read_text().strip()
        self.stopped=0
        self.stop=self.lease["boottime_stop_seconds"]
        if (tuple(self.lease["physical_npu"])!=CARDS or self.lease["boot_id"]!=self.boot
                or self.lease["uid"]!=os.getuid() or not math.isfinite(self.stop)):
            raise Admission(78,"configured physical cards, boot and UID must match the pinned lease")
        self.require_time()
        self.control.mkdir(mode=0o700,parents=True,exist_ok=True)
        if self.control.stat().st_uid!=os.getuid() or self.control.stat().st_mode&0o077:
            raise Admission(78,"scheduler state must be private and owned by this lease UID")

    @contextmanager
    def mutex(self):
        with flock(self.control/"admission.lock",fcntl.LOCK_EX,blocking=True):
            yield

    def stop_request(self,sig,_frame):
        self.stopped=sig

    def require_time(self):
        if self.stopped:
            raise Admission(128+self.stopped,"dispatch canceled before the native owner started")
        now=boottime()
        if self.stop-now<OWNER_LEASE_MIN:
            raise Admission(75,"lease window leaves insufficient time for native owner cleanup")
        return now

    def receipt(self,mode,stage):
        evidence=Path(tempfile.mkdtemp(prefix=f"{mode}-{stage}.",dir=self.control))
        print(f"scheduler_evidence={evidence}",flush=True)
        return evidence

    def active_claim(self):
        # Caller holds admission mutex. Valid TP4 owners hold this flock.
        free=flock(self.claim_lock,fcntl.LOCK_EX)
        if free is not None:
            with free:
                self.claim_path.unlink(missing_ok=True)
            return None
        try:
            claim=json.loads(self.claim_path.read_text())
            if (claim["boot_id"]!=self.boot or claim["phase"] not in ("waiting","dispatching")
                    or not math.isfinite(claim["backfill_cutoff"])):
                raise ValueError("invalid active TP4 reservation")
        except (OSError,ValueError,TypeError,KeyError) as error:
            raise Admission(75,"active TP4 claim has unverified metadata") from error
        return claim

    @staticmethod
    def native_argv(owner,stage,*args):
        return ["/bin/bash",str(owner),stage,*args]

    @staticmethod
    def finish(evidence,child):
        status=child.wait()
        if status<0:
            status=128-status
        json_new(evidence/"native_exit.json",{"status":status,"target_boottime":boottime()})
        return status

    def launch_single(self,stage,card,budget,argv,evidence):
        with ExitStack() as held:
            with self.mutex():
                now=self.require_time()
                claim=self.active_claim()
                if claim and (claim["phase"]!="waiting"
                        or now+budget+CLEANUP_AND_OWNER_SETUP>claim["backfill_cutoff"]):
                    raise Admission(75,"pending TP4 priority prevents this single-card backfill")
                local=flock(self.control/f"physical-{card}.lock",fcntl.LOCK_EX)
                if local is None:
                    raise Admission(75,f"physical card {card} has a scheduler owner")
                held.enter_context(local)
                shared=flock(self.native_group,fcntl.LOCK_SH)
                if shared is None:
                    raise Admission(75,"native TP4 owns the device group")
                held.enter_context(shared)
                # The native single owner acquires this physical lock itself.
                native_slot=flock(Path(f"{self.native_group}.physical-{card}"),fcntl.LOCK_EX)
                if native_slot is None:
                    raise Admission(75,f"physical card {card} has an existing native owner")
                native_slot.close()
                json_new(evidence/"admission.json",{"mode":"single","card":card,"budget":budget,
                    "boot_id":self.boot,"at_boottime":now,"backfill_for":None if claim is None else claim["request_id"],
                    "latest_planned_end":now+budget+CLEANUP_AND_OWNER_SETUP})
                child=subprocess.Popen(self.native_argv(self.single_owner,stage,str(card),str(budget),"--",*argv))
            # Wrapper retains original shared ownership and deduplicates card
            # handoff while the legacy child owns its original physical lock.
            return self.finish(evidence,child)

    def launch_tp4(self,stage,backfill,wait,argv,evidence):
        with self.mutex():
            now=self.require_time()
            claim_fd=flock(self.claim_lock,fcntl.LOCK_EX)
            if claim_fd is None:
                raise Admission(75,"another TP4 reservation has priority")
            deadline=min(self.stop-OWNER_LEASE_MIN,now+wait if wait is not None else self.stop)
            claim={"request_id":evidence.name,"pid":os.getpid(),"boot_id":self.boot,
                   "phase":"waiting","at_boottime":now,"deadline":deadline,
                   "backfill_cutoff":min(now+backfill,deadline)}
            try:
                json_replace(self.claim_path,claim)
                json_new(evidence/"claim.json",claim)
            except BaseException:
                claim_fd.close()
                raise
        try:
            while True:
                with self.mutex():
                    now=self.require_time()
                    if now>=deadline:
                        raise Admission(75,"TP4 did not obtain the native group within its bounded wait")
                    native=flock(self.native_group,fcntl.LOCK_EX)
                    if native is not None:
                        # Keep the admission mutex until the original owner is
                        # spawned, with all new backfill denied in this phase.
                        claim["phase"]="dispatching"
                        try:
                            json_replace(self.claim_path,claim)
                            json_new(evidence/"admission.json",{"mode":"tp4","boot_id":self.boot,
                                    "at_boottime":now,"wait_seconds":now-claim["at_boottime"]})
                        finally:
                            native.close()
                        child=subprocess.Popen(self.native_argv(self.tp4_owner,stage,*argv))
                        break
                time.sleep(min(POLL,max(0,deadline-boottime())))
            return self.finish(evidence,child)
        finally:
            with self.mutex():
                self.claim_path.unlink(missing_ok=True)
                claim_fd.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--backfill-seconds",type=int,default=0)
    parser.add_argument("--wait-seconds",type=int)
    raw=sys.argv[1:]
    if "--" not in raw:
        parser.error("separate the underlying native owner command with --")
    split=raw.index("--")
    options=raw[:split]
    command=raw[split+1:]
    parser.add_argument("mode",choices=("single","tp4"))
    parser.add_argument("stage")
    parser.add_argument("card",nargs="?",type=int)
    parser.add_argument("budget",nargs="?",type=int)
    a=parser.parse_args(options)
    if not STAGE.fullmatch(a.stage) or not command or not 0<=a.backfill_seconds<=900:
        parser.error("invalid safe stage name, command or backfill window")
    if a.wait_seconds is not None and not 1<=a.wait_seconds<=172800:
        parser.error("invalid bounded TP4 wait")
    if a.mode=="single":
        if a.card not in CARDS or a.budget is None or not 1<=a.budget<=9999 or a.backfill_seconds or a.wait_seconds:
            parser.error("single mode requires an allowed physical card and original owner maximum budget")
    elif a.card is not None or a.budget is not None:
        parser.error("TP4 mode has no single-card arguments")
    evidence=None
    try:
        scheduler=Scheduler(a.config)
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,scheduler.stop_request)
        evidence=scheduler.receipt(a.mode,a.stage)
        if a.mode=="single":
            return scheduler.launch_single(a.stage,a.card,a.budget,command,evidence)
        return scheduler.launch_tp4(a.stage,a.backfill_seconds,a.wait_seconds,command,evidence)
    except Admission as denied:
        if evidence is not None:
            json_new(evidence/"admission_denied.json",{"status":denied.status,"reason":str(denied),
                     "target_boottime":boottime()})
        print(str(denied),file=sys.stderr)
        return denied.status


if __name__=="__main__":
    sys.exit(main())
