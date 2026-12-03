#!/usr/bin/env python3
"""Offline flock/signal tests. No production locks, owners, or devices."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


WRAPPER=Path(__file__).with_name("main_admit.py")
OWNER=r"""#!/usr/bin/env bash
set -euo pipefail
stage="$1"; shift
exec 9>>"$FAKE_GROUP"
if [[ "$(basename "$0")" == single.sh ]]; then
    card="$1"; shift 3
    flock -sn 9 || exit 75
    exec 8>>"$FAKE_GROUP.physical-$card"
    flock -xn 8 || exit 75
else
    flock -xn 9 || exit 75
fi
printf '%s\n' "$$" > "$FAKE_RUN/$stage.ready"
while [[ -e "$FAKE_RUN/$stage.hold" ]]; do sleep .02; done
"$@"
"""


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.base=Path(self.temp.name)
        self.control=self.base/"control"
        self.group=self.base/"legacy-group.lock"
        self.env={**os.environ,"FAKE_GROUP":str(self.group),"FAKE_RUN":str(self.base)}
        self.children=[]
        self.pins={}
        for name,path in (("tp4_owner","tp4.sh"),("single_owner","single.sh")):
            item=self.base/path
            item.write_text(OWNER)
            self.pins[name]=self.pin(item)
        self.window=self.base/"window.json"
        self.window.write_text(json.dumps({"physical_npu":[2,3,4,5],"uid":os.getuid(),
            "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "boottime_stop_seconds":time.clock_gettime(time.CLOCK_BOOTTIME)+1000}))
        self.config=self.base/"config.json"
        self.write_config()

    @staticmethod
    def pin(path):
        return {"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

    def write_config(self):
        self.config.write_text(json.dumps({**self.pins,"window":self.pin(self.window),
                    "native_group_lock":str(self.group),"scheduler_state":str(self.control)}))

    def tearDown(self):
        for file in self.base.glob("*.hold"):
            file.unlink()
        for child in self.children:
            try:
                child.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate(timeout=3)
        self.temp.cleanup()

    def start(self,*args,hold=None):
        if hold:
            (self.base/f"{hold}.hold").touch()
        child=subprocess.Popen([sys.executable,"-B",str(WRAPPER),"--config",str(self.config),
              *map(str,args),"--","/bin/true"],env=self.env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        self.children.append(child)
        return child

    def wait_file(self,path):
        stop=time.monotonic()+3
        while not path.exists():
            if time.monotonic()>stop:
                self.fail(f"missing expected offline witness {path.name}")
            time.sleep(.02)

    def done(self,child,status):
        out,err=child.communicate(timeout=5)
        self.assertEqual(child.returncode,status,(out,err))

    def legacy_shared(self):
        lock=self.group.open("a+b")
        fcntl.flock(lock,fcntl.LOCK_SH)
        return lock

    def test_different_singles_overlap_and_same_card_rejected(self):
        one=self.start("single","one",2,3,hold="one")
        self.wait_file(self.base/"one.ready")
        two=self.start("single","two",3,3,hold="two")
        self.wait_file(self.base/"two.ready")
        self.assertIsNone(one.poll())
        self.assertIsNone(two.poll())
        self.done(self.start("single","duplicate",2,3),75)
        self.assertFalse((self.base/"duplicate.ready").exists())
        for name,proc in (("one",one),("two",two)):
            (self.base/f"{name}.hold").unlink()
            self.done(proc,0)

    def test_strict_pending_tp4_blocks_new_singles_and_claims_when_drained(self):
        with self.legacy_shared():
            tp4=self.start("--wait-seconds",5,"tp4","priority",hold="priority")
            self.wait_file(self.control/"tp4.json")
            self.done(self.start("single","late",4,1),75)
            self.done(self.start("tp4","duplicate"),75)
            self.assertFalse((self.base/"priority.ready").exists())
        self.wait_file(self.base/"priority.ready")
        self.done(self.start("single","stillblocked",4,1),75)
        (self.base/"priority.hold").unlink()
        self.done(tp4,0)
        self.assertFalse((self.control/"tp4.json").exists())
        self.done(self.start("single","after",4,1),0)

    def test_fixed_backfill_and_graceful_cancellation(self):
        with self.legacy_shared():
            tp4=self.start("--backfill-seconds",200,"--wait-seconds",240,"tp4","future")
            self.wait_file(self.control/"tp4.json")
            self.done(self.start("single","too_long",3,100),75)
            one=self.start("single","fits",3,10,hold="fits")
            self.wait_file(self.base/"fits.ready")
            two=self.start("single","also_fits",5,15,hold="also_fits")
            self.wait_file(self.base/"also_fits.ready")
            self.assertIsNone(one.poll())
            self.assertIsNone(two.poll())
            self.done(self.start("single","backfill_collision",3,10),75)
            for name,proc in (("fits",one),("also_fits",two)):
                (self.base/f"{name}.hold").unlink()
                self.done(proc,0)
            tp4.send_signal(signal.SIGTERM)
            self.done(tp4,143)
            self.assertFalse((self.control/"tp4.json").exists())
            self.done(self.start("single","resumed",4,200),0)
            self.assertFalse((self.base/"future.ready").exists())

    def test_abandoned_claim_is_stale_after_flock_release(self):
        with self.legacy_shared():
            tp4=self.start("--wait-seconds",10,"tp4","abandoned")
            self.wait_file(self.control/"tp4.json")
            tp4.kill()
            self.done(tp4,-signal.SIGKILL)
            self.assertTrue((self.control/"tp4.json").exists())
            self.done(self.start("single","recover",5,1),0)
            self.assertFalse((self.control/"tp4.json").exists())

    def test_native_physical_lock_is_respected(self):
        with Path(f"{self.group}.physical-4").open("a+b") as physical:
            fcntl.flock(physical,fcntl.LOCK_EX)
            self.done(self.start("single","legacy_collision",4,1),75)
            self.assertFalse((self.base/"legacy_collision.ready").exists())

    def test_validation_closes_at_bad_cards_names_boot_and_deadline(self):
        self.done(self.start("single","bad_card",1,1),2)
        self.done(self.start("single","../bad_path",2,1),2)
        self.assertFalse(self.control.exists())
        window=json.loads(self.window.read_text())
        window["boottime_stop_seconds"]=time.clock_gettime(time.CLOCK_BOOTTIME)+5
        self.window.write_text(json.dumps(window))
        self.write_config()
        self.done(self.start("tp4","expired"),75)
        window["boottime_stop_seconds"]+=1000
        window["boot_id"]="wrong-boot"
        self.window.write_text(json.dumps(window))
        self.write_config()
        self.done(self.start("single","wrongboot",2,1),78)
        self.assertFalse(self.control.exists())

    def test_bounded_claim_times_out_while_native_is_busy(self):
        with self.legacy_shared():
            tp4=self.start("--wait-seconds",1,"tp4","wait_once")
            self.wait_file(self.control/"tp4.json")
            self.done(tp4,75)
            self.assertFalse((self.control/"tp4.json").exists())
            self.assertFalse((self.base/"wait_once.ready").exists())


if __name__=="__main__":
    unittest.main(verbosity=2)
