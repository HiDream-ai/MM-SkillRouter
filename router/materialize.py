"""Expand compact training IDs to the local text/image inputs expected by the trainers."""
import argparse
from pathlib import Path
from .io import keyed, rows, write_rows
from .inputs import image_file, card


def expand(root, split):
    pool = {sid:card(root, row) for sid, row in keyed(root/"skills.jsonl","skill_id").items()}
    for r in rows(root/f"{split}.jsonl"):
        yield {"source_sample_index":r["sample_index"],"query":r["query_text"],
               "query_image":image_file(root,r["image"]),
               "positive_multimodal":pool[r["positive_skill_id"]],
               "negative_multimodals":[pool[s] for s in r["negative_skill_ids"]]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    for split in ("train","valid"):
        write_rows(args.out/f"{split}.jsonl", expand(args.data, split))

