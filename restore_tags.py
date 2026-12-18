"""Verify or recover the eight annotated tags from this archive in a local repository."""
import argparse
import base64
import hashlib
import json
import subprocess

ARCHIVE = 'refs/tags/archive/research-history-20261218'
INDEX_SHA256 = 'efb3c1b3b037e3de4c30ad81f62996479f0a5b3bdc8a34ef75d700bbede4f991'


def git(*args, data=None):
    return subprocess.check_output(['git', '--no-replace-objects', *args], input=data)


def verify():
    oid = git('rev-parse', '--verify', ARCHIVE + '^{commit}').decode().strip()
    raw = git('cat-file', 'blob', oid + ':refs.json')
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise SystemExit('Wrong archive index checksum')
    refs = json.loads(raw)['refs']
    parents = git('rev-list', '--parents', '-1', oid).decode().split()[1:]
    if len(refs) != 8 or parents != [item['commit'] for item in refs.values()]:
        raise SystemExit('Unexpected or incomplete archive ancestry. Fetch full history.')
    for ref, item in refs.items():
        if not ref.startswith('refs/tags/') or item['type'] != 'tag':
            raise SystemExit('Only annotated tags from this archive are supported')
        git('check-ref-format', ref)
        if git('cat-file', '-t', item['commit']).strip() != b'commit':
            raise SystemExit('Missing target ' + ref)
        body = base64.b64decode(item['tag_b64'], validate=True)
        headers = ['object ' + item['commit'], 'type commit', 'tag ' + ref[10:]]
        if body.splitlines()[:3] != [h.encode() for h in headers]:
            raise SystemExit('Tag identity mismatch ' + ref)
        tag = git('hash-object', '-t', 'tag', '--stdin', data=body)
        if tag.decode().strip() != item['oid']:
            raise SystemExit('Object ID mismatch ' + ref)
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--verify', action='store_true')
    action.add_argument('--list', action='store_true')
    action.add_argument('--restore', nargs='+', metavar='FULL_REF')
    action.add_argument('--restore-all', action='store_true')
    args = parser.parse_args()
    refs = verify()
    if args.verify:
        print('Verified', len(refs), 'tag objects and targets')
        return
    if args.list:
        for ref, rec in refs.items():
            print(ref, rec['oid'], rec['commit'])
        return
    selected = list(refs) if args.restore_all else list(dict.fromkeys(args.restore))
    if set(selected) - set(refs):
        parser.error('Only listed full tag names are allowed')
    commands = []
    for ref in selected:
        item = refs[ref]
        body = base64.b64decode(item['tag_b64'], validate=True)
        oid = git('hash-object', '-w', '-t', 'tag', '--stdin', data=body).decode().strip()
        if oid != item['oid']:
            raise SystemExit('Write verification failed for ' + ref)
        commands.append('create ' + ref + ' ' + oid + '\n')
    # One create-only transaction. Existing refs abort the entire group.
    git('update-ref', '--no-deref', '--stdin', data=''.join(commands).encode())
    print('Restored', len(commands), 'local tags. No branches or remotes changed.')


if __name__ == '__main__':
    main()
