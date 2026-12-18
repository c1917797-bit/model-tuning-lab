"""Inspect the single history archive or restore selected Git refs locally."""
import argparse
import base64
import hashlib
import json
import subprocess

TAG = "refs/tags/archive/history-20261218"
TAG_OID = "6be33b6fc1fbd2b4aef4726130a24f0c70c1dc5c"
INDEX_SHA256 = "532cb8041b46742a136de8d393286998adbde1a0c036639c94e49bacdd38bf78"


def git(*args, data=None):
    return subprocess.check_output(["git", "--no-replace-objects", *args], input=data)


def verify():
    try:
        actual = git("rev-parse", "--verify", "--quiet", TAG).decode().strip()
    except subprocess.CalledProcessError:
        raise SystemExit(f"Missing archive. Run git fetch --no-tags origin tag {TAG[10:]}") from None
    if actual != TAG_OID:
        raise SystemExit("Unexpected archive tag identity")
    raw = git("cat-file", "blob", TAG_OID + ":refs.json")
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise SystemExit("Archive index checksum mismatch")
    index = json.loads(raw)
    parents = git("rev-list", "--parents", "-1", TAG_OID).decode().split()[1:]
    if parents != list(index["parents"].values()):
        raise SystemExit("Incomplete archive ancestry. Fetch full history first.")
    refs = index["refs"]
    history = set(git("rev-list", TAG_OID).decode().splitlines())
    for name, item in refs.items():
        if not name.startswith(("refs/heads/", "refs/tags/")):
            raise SystemExit(f"Unexpected reference namespace for {name}")
        target = item["commit"]
        if target not in history:
            raise SystemExit(f"Unreachable commit for {name}")
        if item["type"] == "tag":
            body = base64.b64decode(item["tag_b64"], validate=True)
            if not body.startswith(f"object {target}\ntype commit\n".encode()):
                raise SystemExit(f"Tag target mismatch for {name}")
            header = f"tag {len(body)}\0".encode()
            if hashlib.sha1(header + body).hexdigest() != item["oid"]:
                raise SystemExit(f"Tag object mismatch for {name}")
        elif item["type"] != "commit" or item["oid"] != target:
            raise SystemExit(f"Invalid direct reference for {name}")
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", action="store_true", help="check the archive without writes")
    action.add_argument("--list", action="store_true", help="list original names and commits")
    action.add_argument("--resolve", metavar="FULL_REF",
                        help="print the original object ID, commit and type as JSON without creating refs")
    action.add_argument("--restore", nargs="+", metavar="FULL_REF",
                        help="create the listed local refs in one transaction without overwriting")
    args = parser.parse_args()
    refs = verify()
    if args.verify:
        print(f"Verified {len(refs)} archived references")
    elif args.list:
        for name, item in refs.items():
            print(name, item["commit"], item["type"])
    elif args.resolve is not None:
        if args.resolve not in refs:
            parser.error(f"Name outside this archive: {args.resolve}")
        print(json.dumps({key: refs[args.resolve][key] for key in ("oid", "commit", "type")}))
    else:
        unknown = set(args.restore) - refs.keys()
        if unknown:
            parser.error(f"Names outside this archive: {sorted(unknown)}")
        commands = []
        for name in dict.fromkeys(args.restore):
            item = refs[name]
            if item["type"] == "tag":
                body = base64.b64decode(item["tag_b64"], validate=True)
                oid = git("hash-object", "-w", "-t", "tag", "--stdin", data=body)
                if oid.decode().strip() != item["oid"]:
                    raise SystemExit(f"Failed to restore tag object for {name}")
            commands.append(f"create {name} {item['oid']}\n")
        git("update-ref", "--no-deref", "--stdin", data="".join(commands).encode())
        print(f"Created {len(commands)} local references. No remote changes.")


if __name__ == "__main__":
    main()
