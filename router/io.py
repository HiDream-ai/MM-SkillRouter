import json
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON at {path}, line {number}") from exc


def keyed(path, key):
    result = {}
    for item in rows(path):
        name = item[key]
        if name in result:
            raise ValueError(f"Duplicate {key}={name!r} in {path}")
        result[name] = item
    if not result:
        raise ValueError(f"Empty file: {path}")
    return result


def write_rows(path, items):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def document(skill):
    return skill["skill_summary"] + "\n" + json.dumps(skill["skill_schema"], ensure_ascii=False, sort_keys=True)

