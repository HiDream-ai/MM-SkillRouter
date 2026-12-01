"""Export the evaluation fields read by SkillRouter-main's custom multimodal loader."""
import argparse
import json
from pathlib import Path


def export(pool, dest):
    names = set()
    with pool.open(encoding="utf-8") as src, dest.open("x", encoding="utf-8") as out:
        for line in src:
            row = json.loads(line)
            name = row["skill_name"]
            sid = f"custom_skill-{row['sample_index']:05d}"
            card = Path(row["image_overview"])
            if name in names or sid != card.parent.name or not row["retrieval_text"].strip():
                raise ValueError(f"Invalid evaluation row for {name}")
            names.add(name)
            record = {"skill_name":name, "retrieval_text":row["retrieval_text"],
                      "image_overview":f"cards/{sid}/{card.name}"}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(names)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(export(args.pool, args.output))

