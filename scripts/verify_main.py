"""Run the offline checks for a full checkout. No host access or Git writes."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ("docs/GENERAL_EVOLUTION.md", "docs/PG_AUTONOMY.md", "docs/PG_OPTIMIZER.md", "docs/PAPER_GRAPH.md", "docs/SKILL_EVOLUTION.md", "README.md", "AGENTS.md", ".agents/HANDOFF.md", "docs/RUNBOOK.md",
          "docs/ACTIVE_WORKSTREAMS.md", "docs/SKILL_ACCEPTANCE.md",
          "docs/SKILL_REPLAY.md", "docs/DEVICE_EVIDENCE.md", "deliveries/README.md",
          "examples/hypic-prefix-replay/README.md", "deliveries/q38-weave/0.2.0/REPLAY.md")
# Historical directories can also contain deployment scripts. Run only reviewed CPU suites.
SUITES = (
    "tests",
    ".agents/workstreams/lesson-records-20261013",
    ".agents/workstreams/cannbot-operator-evidence-20261217",
    ".agents/workstreams/310p3-msprof-feedback-20261217",
    ".agents/workstreams/qwen-retention-20261218",
)


def bash_path() -> str:
    """On Windows, bash.exe in System32 forwards native paths to WSL."""
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            for parent in Path(git).resolve().parents[:3]:
                candidate = parent / "bin" / "bash.exe"
                if candidate.is_file():
                    return str(candidate)
        raise RuntimeError("Install Git for Windows and put its git.exe on PATH")
    shell = shutil.which("bash")
    if not shell:
        raise RuntimeError("Bash is required")
    return shell


def check_guides(root: Path, archive: str) -> int:
    """Check relative Markdown links and executable archive fetch examples."""
    links = 0
    for name in GUIDES:
        path = root / name
        code = False
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                code = not code
                continue
            for tag in re.findall(r"git fetch (?:--no-tags )?origin tag ([\w./-]+)", line):
                if "refs/tags/" + tag != archive:
                    raise ValueError(f"{name}:{line_no} references a retired fetch target: {tag}")
            if code:
                continue
            for href in re.findall(r"\]\(([^)\s]+)\)", line):
                url = urlsplit(href)
                if url.scheme or url.netloc or not url.path:
                    continue
                target = (path.parent / unquote(url.path)).resolve()
                if not target.is_relative_to(root) or not target.exists():
                    raise ValueError(f"{name}:{line_no} missing repository path: {href}")
                links += 1
        if code:
            raise ValueError(f"{name} has an unclosed code example")
    return links


def run_tests() -> int:
    total = 0
    for folder in SUITES:
        suite = unittest.TestLoader().discover(str(ROOT / folder))
        if not suite.countTestCases():
            raise RuntimeError(f"No tests found in {folder}")
        print(f"Checking {folder}", flush=True)
        result = unittest.TextTestRunner().run(suite)
        if not result.wasSuccessful() or result.skipped:
            raise RuntimeError(f"Failed or skipped tests in {folder}")
        total += result.testsRun
    return total


def main() -> None:
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 or later with PyYAML 6.")
    import restore_archive

    os.chdir(ROOT)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    env = dict(os.environ, PYTHON=Path(sys.executable).as_posix())
    subprocess.run([bash_path(), "scripts/validate-mst.sh"], env=env, check=True)
    records = restore_archive.verify()
    links = check_guides(ROOT, restore_archive.TAG)
    print(f"Verified {len(records)} archived refs and {links} guide links", flush=True)
    subprocess.run([sys.executable, '-B', 'scripts/skill_evolution.py'], env=env, check=True)
    subprocess.run([sys.executable, '-B', 'scripts/paper_graph.py', 'replay'], env=env, check=True)
    subprocess.run([sys.executable, '-B', 'scripts/lesson_review.py'], env=env, check=True)
    subprocess.run([sys.executable, '-B', 'scripts/maintainer_evolution.py', '--check'],
                   stdout=subprocess.DEVNULL, env=env, check=True)
    total = run_tests()
    print(f"PASS: {total} offline tests. Device, performance and quality gates are separate.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"FAIL: {exc}") from exc
