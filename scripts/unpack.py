"""Verify archive checksums and unpack selected groups into a new data directory."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
from export_data import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1]/"data/manifest.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", nargs="+", choices=["benchmark","cards","training","evaluation"], default=["benchmark","cards","training","evaluation"])
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output directory.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))["archives"]
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp)/"data"
        root.mkdir()
        selected = [e for e in entries if e["group"] in args.groups]
        if {e["group"] for e in selected} != set(args.groups):
            raise ValueError("Archive manifest is missing a required group.")
        for e in selected:
            name = e["name"]
            if Path(name).name != name:
                raise ValueError(name)
            path = args.archives/name
            if path.stat().st_size != e["bytes"] or digest(path) != e["sha256"]:
                raise ValueError(f"Checksum/size mismatch: {name}")
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    dest = (root/member.filename).resolve()
                    if not dest.is_relative_to(root.resolve()):
                        raise ValueError(f"Unsafe archive member: {member.filename}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
        root.rename(args.out)


if __name__ == "__main__":
    main()

