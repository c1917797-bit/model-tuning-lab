"""Only an isolated checkout of the exact source may publish the learned graph."""
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile

from .procedural_graph import require
from .gates import verify_extension

GRAPH = '.agents/paper-graph.json'


def git(root, *args):
    return sp.check_output(['git', '-C', str(root), *args], text=True).strip()


def remote_head(root):
    return git(root, 'ls-remote', '--exit-code', 'origin', 'refs/heads/main').split()[0]


def verify(root, base):
    for command in (['scripts/skill_evolution.py', '--base-commit', base],
                    ['scripts/verify_main.py']):
        sp.run([sys.executable, '-B', *command], cwd=root, check=True, stdout=sys.stderr)


def promote(root, expected, candidate, runner=verify):
    require(not git(root, 'status', '--porcelain'), 'dirty checkout')
    require(expected == git(root, 'rev-parse', 'HEAD') == remote_head(root), 'main drift')
    url = git(root, 'remote', 'get-url', '--push', 'origin')
    require(url == git(root, 'remote', 'get-url', 'origin'), 'split remotes')
    with tempfile.TemporaryDirectory(prefix='pg-promotion-') as tmp:
        stage = Path(tmp) / 'stage'
        git(root, 'clone', '--no-local', '-q', '-c', 'core.longpaths=true', '--branch', 'main',
            '--', url, str(stage))
        require(git(stage, 'rev-parse', 'HEAD') == expected, 'main advanced')
        path = stage / GRAPH
        require(not path.is_symlink() and path.resolve().is_relative_to(stage.resolve()), 'unsafe path')
        base = json.loads(path.read_text('utf8'))
        verify_extension(base, candidate)
        require(base != candidate, 'no change')
        path.write_text(json.dumps(candidate, ensure_ascii=False, indent=2)+'\n', 'utf8', newline='\n')
        git(stage, 'add', '--', GRAPH)
        require(git(stage, 'diff', '--cached', '--name-only') == GRAPH, 'unexpected patch')
        tree = git(stage, 'write-tree')
        runner(stage, expected)
        require(tree == git(stage, 'write-tree') and not git(stage, 'diff', '--name-only')
                and not git(stage, 'ls-files', '--others', '--exclude-standard'), 'validation drift')
        git(stage, 'diff', '--cached', '--check')
        git(stage, '-c', 'user.name=PG Maintainer', '-c', 'user.email=pg@localhost',
            'commit', '-qm', 'Promote validated Paper-to-Ascend decision graph')
        head = git(stage, 'rev-parse', 'HEAD')
        require(git(stage, 'rev-parse', 'HEAD^') == expected and
                git(stage, 'rev-parse', 'HEAD^{tree}') == tree and remote_head(stage) == expected,
                'stale promotion')
        git(stage, 'push', '--no-follow-tags', 'origin', head+':refs/heads/main')
        require(remote_head(stage) == head, 'verify remote tip before retry')
        return head
