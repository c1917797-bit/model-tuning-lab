"""Check repository skill routing metadata against actual SKILL.md frontmatter."""
import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("Install PyYAML with the test extra or run python -m pip install 'PyYAML>=6,<7'")


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"duplicate YAML key near line {node.start_mark.line + 1}")
        return result


def mapping(text, source):
    try:
        data = yaml.load(text, Loader=UniqueLoader)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{source}: expected YAML mapping")
    return data


def present(value):
    return isinstance(value, str) and bool(value.strip())


def validate(root):
    registry = root / ".agents/skills.registry.yaml"
    skills = root / ".agents/skills"
    data = mapping(registry.read_text(encoding="utf-8"), registry)
    entries = data.get("skills")
    if data.get("schema") != "mst/v1" or not isinstance(entries, list) or not entries:
        raise ValueError(f"{registry}: expected mst/v1 with a nonempty skills list")

    seen = set()
    for index, entry in enumerate(entries, 1):
        name = entry.get("id") if isinstance(entry, dict) else None
        if not present(name) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
            raise ValueError(f"{registry}: invalid id at entry {index}")
        if name in seen:
            raise ValueError(f"duplicate skill id: {name}")
        seen.add(name)
        if entry.get("path") != f".agents/skills/{name}":
            raise ValueError(f"{name}: path must match id")
        if entry.get("status") not in ("stable", "experimental", "deprecated"):
            raise ValueError(f"{name}: unknown status")
        purpose = entry.get("purpose")
        if not present(purpose) or purpose.strip().startswith("Generated from "):
            raise ValueError(f"{name}: missing or placeholder purpose")
        for field in ("triggers", "scope"):
            values = entry.get(field)
            if not isinstance(values, list) or not values or not all(map(present, values)):
                raise ValueError(f"{name}: {field} must list nonempty strings")

        path = skills / name / "SKILL.md"
        if not path.is_file() or path.parent.is_symlink() or path.is_symlink():
            raise ValueError(f"{name}: missing or linked SKILL.md")
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines[:1] != ["---"] or "---" not in lines[1:]:
            raise ValueError(f"{path}: missing frontmatter delimiter")
        header = mapping("\n".join(lines[1:lines.index("---", 1)]), path)
        if header.get("name") != name or not present(header.get("description")):
            raise ValueError(f"{path}: invalid frontmatter name or description")

    unregistered = {p.parent.name for p in skills.glob("*/SKILL.md")} - seen
    if unregistered:
        raise ValueError(f"unregistered skills: {', '.join(sorted(unregistered))}")
    return len(seen)


if __name__ == "__main__":
    try:
        count = validate(Path(__file__).resolve().parents[1])
    except (OSError, ValueError) as error:
        sys.exit(f"FAIL: {error}")
    print(f"PASS: {count} registered skills match their files and routing metadata")
