"""Inspect the December archive or restore selected names locally, without overwrites."""
import argparse
import base64
import hashlib
import json
import subprocess

TAG = "refs/tags/archive/index-20261218"
TAG_OID = "86b6663b076dd6daee2d6159145d41a54540cd3a"
INDEX_SHA256 = "b86f69acd40e6a183668277c9bf64543cc9279ae0a68432b237c5958a221e5a6"


def git(*args, data=None):
    return subprocess.check_output(["git", "--no-replace-objects", *args], input=data)


def verify():
    if git("rev-parse", "--verify", TAG).decode().strip() != TAG_OID:
        raise SystemExit("Unexpected archive tag identity")
    raw = git("cat-file", "blob", TAG_OID + ":refs.json")
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise SystemExit("Archive index checksum mismatch")
    refs = json.loads(raw)["refs"]
    history = set(git("rev-list", TAG_OID).decode().splitlines())
    for name, item in refs.items():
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
    action.add_argument("--restore", nargs="+", metavar="FULL_REF",
                        help="create the listed local refs in one transaction")
    args = parser.parse_args()
    refs = verify()
    if args.verify:
        print(f"Verified {len(refs)} archived references")
    elif args.list:
        for name, item in refs.items():
            print(name, item["commit"], item["type"])
    else:
        unknown = set(args.restore) - refs.keys()
        if unknown:
            parser.error(f"Names outside this archive: {sorted(unknown)}")
        commands = []
        for name in dict.fromkeys(args.restore):
            item = refs[name]
            if item["type"] == "tag":
                body = base64.b64decode(item["tag_b64"])
                oid = git("hash-object", "-w", "-t", "tag", "--stdin", data=body)
                if oid.decode().strip() != item["oid"]:
                    raise SystemExit(f"Failed to restore tag object for {name}")
            commands.append(f"create {name} {item['oid']}\n")
        git("update-ref", "--no-deref", "--stdin", data="".join(commands).encode())
        print(f"Created {len(commands)} local references. No remote changes.")


if __name__ == "__main__":
    main()
