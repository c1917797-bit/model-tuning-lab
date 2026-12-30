"""Local public-suite ingestion and scoring. HumanEval execution is isolated and opt-in."""

from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import uuid

from switch_trial import digest, require
from switch_tuning import bound_sha

SUBJECTS = tuple(
    """
abstract_algebra anatomy astronomy business_ethics clinical_knowledge college_biology
college_chemistry college_computer_science college_mathematics college_medicine college_physics
computer_security conceptual_physics econometrics electrical_engineering elementary_mathematics
formal_logic global_facts high_school_biology high_school_chemistry high_school_computer_science
high_school_european_history high_school_geography high_school_government_and_politics
high_school_macroeconomics high_school_mathematics high_school_microeconomics high_school_physics
high_school_psychology high_school_statistics high_school_us_history high_school_world_history
human_aging human_sexuality international_law jurisprudence logical_fallacies machine_learning
management marketing medical_genetics miscellaneous moral_disputes moral_scenarios nutrition
philosophy prehistory professional_accounting professional_law professional_medicine
professional_psychology public_relations security_studies sociology us_foreign_policy
virology world_religions
""".split()
)
LETTERS = "ABCD"
MMLU_SIZE = 14042
HUMAN_SIZE = 164
MAX_FILE = 256 << 20


def _sha(data):
    return sha256(data).hexdigest()


def _read(p):
    require(
        p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= MAX_FILE,
        "missing, linked or oversized public source",
    )
    return p.read_bytes()


def _snapshot(dataset, path):
    p = Path(path)
    require(
        dataset in ("mmlu", "humaneval") and not p.is_symlink(), "unknown dataset or linked path"
    )
    if p.is_file():
        blob = _read(p)
        return blob, _sha(blob)
    require(dataset == "mmlu" and p.is_dir(), "need original public dataset")
    if p.name == "test" and not (p / "test").exists():
        p = p.parent
    if (p / "data").is_dir():
        p = p / "data"
    require(not p.is_symlink(), "linked data directory")
    files = {}
    for split in ("test", "dev"):
        d = p / split
        if split == "test" and not d.is_dir():
            d = p
        require(not d.is_symlink(), "linked subject directory")
        for f in sorted(d.glob("*_" + split + ".csv")):
            if not f.name.startswith("."):
                files[split + "/" + f.name] = _read(f)
    require(files, "no local MMLU files")
    return files, digest(sorted([k, _sha(v)] for k, v in files.items()))


def dataset_sha256(dataset, path):
    """Pin archive bytes or the complete canonical (relative name, file hash) manifest."""
    return _snapshot(dataset, path)[1]


def _tar(blob):
    files = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as archive:
        for i, member in enumerate(archive):
            p = PurePosixPath(member.name)
            require(
                i < 10000
                and not p.is_absolute()
                and ".." not in p.parts
                and "\\" not in member.name,
                "invalid tar member",
            )
            split = p.parent.name
            if (
                split not in ("dev", "test")
                or p.name.startswith(".")
                or not p.name.endswith(".csv")
            ):
                continue
            key = f"{split}/{p.name}"
            total += member.size
            require(
                member.isreg()
                and not (member.islnk() or member.issym())
                and 0 < member.size <= MAX_FILE
                and total <= MAX_FILE
                and key not in files,
                "unexpected MMLU member",
            )
            with archive.extractfile(member) as f:
                files[key] = f.read()
    return files


def _csv(blob):
    result = []
    with io.StringIO(blob.decode("utf-8-sig"), newline="") as src:
        for row in csv.reader(src, strict=True):
            require(
                len(row) == 6 and row[0].strip() and row[-1] in tuple(LETTERS),
                "expected question, four MMLU choices and a single A-D label",
            )
            result.append(row)
    require(result, "empty MMLU subject")
    return result


def _question(row, answer):
    choices = "".join(f"\n{k}. {value}" for k, value in zip(LETTERS, row[1:5]))
    return row[0] + choices + "\nAnswer:" + (" " + row[-1] + "\n\n" if answer else "")


def _mmlu(files, shots, complete):
    require(type(shots) is int and shots in (0, 5), "freeze either zero or five MMLU examples")
    splits = {"test": {}, "dev": {}}
    for path, blob in files.items():
        split, name = path.split("/")
        key = name.removesuffix(f"_{split}.csv")
        require(key in SUBJECTS and key not in splits[split], "unexpected or repeated MMLU subject")
        splits[split][key] = blob
    subjects = sorted(splits["test"])
    require(
        subjects and (not complete or set(subjects) == set(SUBJECTS)), "need all 57 MMLU subjects"
    )
    rows = []
    for subject in subjects:
        prefix = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        if shots:
            require(subject in splits["dev"], "missing five-shot MMLU demonstrations")
            demos = _csv(splits["dev"][subject])
            require(len(demos) == 5, "incomplete MMLU dev set")
            prefix += "".join(_question(row, True) for row in demos)
        for i, row in enumerate(_csv(splits["test"][subject])):
            rows.append(
                dict(
                    id=f"{subject}/{i}",
                    category=subject,
                    shots=shots,
                    prompt=prefix + _question(row, False),
                    answer=row[-1],
                )
            )
    require(not complete or len(rows) == MMLU_SIZE, "incomplete MMLU test split")
    return rows


def _unique(items):
    result = {}
    for k, v in items:
        require(k not in result, "duplicate JSON key")
        result[k] = v
    return result


def _human(blob, complete):
    if blob.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
            blob = stream.read(MAX_FILE + 1)
    require(0 < len(blob) <= MAX_FILE, "empty or oversized HumanEval")
    rows = []
    seen = set()
    for line in blob.decode("utf-8-sig").split("\n"):
        if not line.strip():
            continue
        item = json.loads(line, object_pairs_hook=_unique)
        key = item["task_id"]
        require(
            type(key) is str
            and re.fullmatch(r"HumanEval/(0|[1-9]\d*)", key)
            and key not in seen
            and all(
                type(item[k]) is str and item[k].strip() for k in ("prompt", "test", "entry_point")
            )
            and item["entry_point"].isidentifier(),
            "invalid HumanEval question",
        )
        seen.add(key)
        # Discard canonical_solution entirely. Never include a test body in generation.
        rows.append(
            dict(
                id=key,
                category="all",
                prompt=item["prompt"],
                test=item["test"],
                entry_point=item["entry_point"],
            )
        )
    require(
        rows and (not complete or seen == {f"HumanEval/{i}" for i in range(HUMAN_SIZE)}),
        "need the original 164 HumanEval tasks",
    )
    return rows


def load(dataset, path, *, expected_sha256=None, shots=5, complete=True):
    """Load exact files without downloads or extraction. Partial loads are for diagnostics."""
    raw, pin = _snapshot(dataset, path)
    require(
        type(complete) is bool and (expected_sha256 is None or pin == expected_sha256),
        "different public evaluation source",
    )
    if dataset == "humaneval":
        return _human(raw, complete)
    if type(raw) is bytes:
        if Path(path).suffix == ".csv":
            raw = {"test/" + Path(path).name: raw}
        else:
            raw = _tar(raw)
    return _mmlu(raw, shots, complete)


def build_case(dataset, row):
    if dataset == "mmlu":
        return row["prompt"], row["answer"]
    require(dataset == "humaneval", "unknown quality suite")
    return row["prompt"], digest([row["id"], row["entry_point"], row["test"]])


class SandboxUnavailable(RuntimeError):
    """No independent isolation proof. Never convert this condition into an incorrect answer."""


def _check_access(ok):
    if not ok:
        raise SandboxUnavailable("missing, denied or unverified isolated HumanEval execution")


class TrustedJudge:
    """Bind an operator-approved isolated grading service. Never import code from a case."""

    def __init__(self, *, identity, evaluate, authorize):
        _check_access(
            type(identity) is dict
            and bound_sha(identity.get("runner_sha256"))
            and bound_sha(identity.get("policy_sha256"))
            and identity.get("network") is False
            and identity.get("writable_host") is False
            and identity.get("isolated") is True
            and type(identity.get("timeout_s")) is int
            and 1 <= identity["timeout_s"] <= 30
            and callable(evaluate)
            and callable(authorize)
        )
        self.identity = dict(identity)
        self._pin = digest(identity)
        self._evaluate = evaluate
        self._authorize = authorize

    def judge(self, row, text):
        request = dict(
            schema="switch-humaneval-judge/v1",
            sample=uuid.uuid4().hex,
            task_id=row["id"],
            runner_identity_sha256=self._pin,
            reference_sha256=build_case("humaneval", row)[1],
            prompt_sha256=_sha(row["prompt"].encode()),
            completion_sha256=_sha(text.encode()),
        )
        pin = digest(request)
        _check_access(digest(self.identity) == self._pin and self._authorize(dict(request)) == pin)
        reply = self._evaluate(
            dict(
                request=request,
                request_sha256=pin,
                prompt=row["prompt"],
                completion=text,
                test=row["test"],
                entry_point=row["entry_point"],
            )
        )
        _check_access(
            type(reply) is dict
            and digest(request) == pin
            and reply.get("request_sha256") == pin
            and reply.get("isolation_sha256") == self._pin
            and reply.get("status") in ("passed", "failed", "timed_out")
            and bound_sha(reply.get("evidence_sha256"))
        )
        return {
            k: reply[k] for k in ("status", "request_sha256", "isolation_sha256", "evidence_sha256")
        }


# Sent as the fixed *container* entry point. No host eval, import, shell or path
# interpolates a prediction. A normal early exit cannot be mistaken for success.
_JUDGE = """
import json, os, signal, sys
data=json.load(sys.stdin)
receipt=os.dup(1)
os.dup2(os.open(os.devnull,os.O_WRONLY),1)
mark=data["request_sha256"].encode("ascii")
write=os.write
def expire(signum,frame):
    os._exit(92)
signal.signal(signal.SIGALRM,expire)
signal.alarm(data["timeout_s"])
program=data["prompt"]+data["completion"]+"\\n"+data["test"]+"\\ncheck("+data["entry_point"]+")"
exit_process=os._exit
try:
    exec(compile(program,"<isolated-humaneval>","exec"),{})
except BaseException:
    exit_process(91)
write(receipt,mark)
exit_process(90)
"""


class RunscSandbox(TrustedJudge):
    """Single-use containers on a local Docker daemon with a mandatory gVisor runtime."""

    def __init__(self, *, image, authorize, timeout_s=3):
        require(
            type(image) is str
            and re.fullmatch(r"[a-z0-9][a-z0-9.:/_-]*@sha256:[0-9a-f]{64}", image)
            and bound_sha(image[-64:]),
            "need a preinstalled Python image by immutable digest",
        )
        self._cli = ("/usr/bin/docker", "--host=unix:///var/run/docker.sock")
        self._flags = (
            "--runtime=runsc",
            "--pull=never",
            "--network=none",
            "--ipc=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--user=65534:65534",
            "--pids-limit=16",
            "--memory=512m",
            "--memory-swap=512m",
            "--cpus=1",
            "--ulimit=core=0:0",
            "--ulimit=nofile=64:64",
            "--ulimit=fsize=0:0",
            "--log-driver=none",
            "--entrypoint=/usr/local/bin/python3",
            image,
            "-I",
            "-B",
            "-c",
            _JUDGE,
        )
        super().__init__(
            identity=dict(
                runner_sha256=_sha(_JUDGE.encode()),
                policy_sha256=digest(self._flags),
                network=False,
                writable_host=False,
                isolated=True,
                timeout_s=timeout_s,
                runtime="runsc",
                image_sha256=image[-64:],
            ),
            authorize=authorize,
            evaluate=self._run,
        )

    def _run(self, case):
        _check_access(
            Path("/var/run/docker.sock").is_socket()
            and self.identity["policy_sha256"] == digest(self._flags)
        )
        name = "mst-humaneval-" + uuid.uuid4().hex
        opts = dict(
            stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin", "DOCKER_CONFIG": "/nonexistent"},
        )
        payload = json.dumps(dict(case, timeout_s=self.identity["timeout_s"])).encode()
        try:
            # A bounded, private pipe receives only the completed check's
            # per-run marker. Never accumulate arbitrary candidate output.
            read_fd, write_fd = os.pipe()
            with os.fdopen(read_fd, "rb", buffering=0) as reader:
                with os.fdopen(write_fd, "wb", buffering=0) as writer:
                    result = subprocess.run(
                        [*self._cli, "run", "--rm", "-i", "--name", name, *self._flags],
                        input=payload,
                        stdout=writer,
                        timeout=self.identity["timeout_s"] + 30,
                        **opts,
                    )
                marker = reader.read(65)
        except subprocess.TimeoutExpired as exc:
            # Remove only this invocation's fresh, private container. The outer
            # watchdog is infrastructure, not a measured per-candidate timeout.
            subprocess.run(
                [*self._cli, "rm", "-f", name], timeout=10, stdout=subprocess.DEVNULL, **opts
            )
            raise SandboxUnavailable("isolated grader watchdog expired; verify cleanup") from exc
        except OSError as exc:
            raise SandboxUnavailable("isolated grader unavailable") from exc
        status = {90: "passed", 91: "failed", 92: "timed_out"}.get(result.returncode)
        _check_access(status is not None)
        if status == "passed":
            _check_access(marker == case["request_sha256"].encode("ascii"))
        return dict(
            request_sha256=case["request_sha256"],
            isolation_sha256=self._pin,
            status=status,
            evidence_sha256=digest([name, case["request_sha256"], self._pin, result.returncode]),
        )


def _summary(dataset, rows, outcomes):
    categories = defaultdict(list)
    for row, ok in zip(rows, outcomes):
        categories[row["category"]].append(ok)
    n = len(rows)
    return dict(
        dataset=dataset,
        count=n,
        correct=sum(outcomes),
        score=sum(outcomes) / n,
        outcomes=outcomes,
        category_scores={k: sum(values) / len(values) for k, values in categories.items()},
    )


def _aligned(rows, values):
    require(
        rows and len(rows) == len(values) and len({r["id"] for r in rows}) == len(rows),
        "missing or duplicated evaluation outputs",
    )


def score_choices(rows, logprobs):
    """Original four-choice decision when the transport provides A-D log probabilities."""
    _aligned(rows, logprobs)
    outcomes = []
    for row, values in zip(rows, logprobs):
        require(
            set(values) == set(LETTERS)
            and all(
                type(x) in (float, int) and math.isfinite(x) and x <= 0 for x in values.values()
            ),
            "need four real, finite choice log probabilities",
        )
        outcomes.append(max(LETTERS, key=values.get) == row["answer"])
    return dict(_summary("mmlu", rows, outcomes), metric="accuracy_choice_logprob")


def score(dataset, rows, predictions, *, sandbox=None):
    """One generation per sample per run. Do not mix public score modes or omit failures."""
    _aligned(rows, predictions)
    require(all(type(text) is str for text in predictions), "expected raw model responses")
    if dataset == "mmlu":
        outcomes = [text.strip() == row["answer"] for row, text in zip(rows, predictions)]
        return dict(_summary(dataset, rows, outcomes), metric="accuracy_exact_letter")
    require(dataset == "humaneval", "unknown quality suite")
    _check_access(isinstance(sandbox, TrustedJudge))
    receipts = [sandbox.judge(row, text) for row, text in zip(rows, predictions)]
    _check_access(len({r["evidence_sha256"] for r in receipts}) == len(rows))
    results = [r["status"] == "passed" for r in receipts]
    report = _summary(dataset, rows, results)
    return dict(report, metric="pass@1", pass_at_1=report["score"], judgments=receipts)
