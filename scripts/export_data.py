"""Build portable release archives from the organized corpus and decontaminated splits."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from export_eval_pool import export as export_eval_pool


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_row(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def archive(group, sources, output):
    parts = []
    size = 0
    shard = None
    try:
        for name, source in sources:
            length = source.stat().st_size
            if shard is None or size + length > 750 * 1024**2:
                if shard is not None:
                    shard.close()
                path = output / f"{group}-{len(parts)+1:03}.zip"
                parts.append(path)
                shard = zipfile.ZipFile(path, "x", allowZip64=True)
                size = 0
            compression = zipfile.ZIP_STORED if source.suffix == ".png" else zipfile.ZIP_DEFLATED
            shard.write(source, name, compress_type=compression)
            size += length
    finally:
        if shard is not None:
            shard.close()
    return [{"group":group,"name":p.name,"bytes":p.stat().st_size,"sha256":digest(p)} for p in parts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("organized", "train-dir", "output"):
        parser.add_argument("--"+option, required=True, type=Path)
    args = parser.parse_args()
    root = args.organized.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    work = output / "tables"
    work.mkdir()
    cards = {}
    query_images = {}
    train_images = {}
    by_index = {}
    names = set()
    counts = {}
    with (work/"skills.jsonl").open("w", encoding="utf-8") as out:
        for r in rows(root/"skills.jsonl"):
            sid = r["skill_id"]
            assert r["sample_index"] not in by_index and r["skill_name"] not in names
            by_index[r["sample_index"]] = sid
            names.add(r["skill_name"])
            def card(path):
                target = f"cards/{sid}/{Path(path).name}"
                source = (root/path).resolve()
                assert source.is_relative_to(root) and source.is_file()
                cards[target] = source
                return target
            write_row(out, {**{k:r[k] for k in ("skill_id","skill_name","sample_index","category","class_id","skill_body","skill_schema","skill_summary")},
                "cards":[card(p) for p in r["candidate_card_images"]],
                "selected_cards":[card(p) for p in r["skill_card_images"]]})
    counts["skills"] = len(names)
    counts["cards"] = len(cards)
    images = 0
    ids = set()
    with (work/"queries-500.jsonl").open("w",encoding="utf-8") as qout, (work/"qrels-500.jsonl").open("w",encoding="utf-8") as gout:
        for r in rows(root/"test/queries_multigold_500_v1_multimodal.jsonl"):
            idx = r["sample_index"]
            assert idx not in ids
            ids.add(idx)
            image = None
            if r.get("image_path") or r.get("copied_image_path"):
                src = (root/(r.get("image_path") or r["copied_image_path"])).resolve()
                assert src.is_relative_to(root) and src.is_file()
                image = f"query-images/test/{idx}{src.suffix}"
                if image in query_images:
                    assert digest(query_images[image]) == digest(src)
                query_images[image] = src
                images += 1
            write_row(qout,{"sample_index":idx,"query_text":r["query_text"],"image":image})
            gold = {k:r[k] for k in ("sample_index","strict_gold_skill_names","acceptable_gold_skill_names","label_policy")}
            assert set(gold["strict_gold_skill_names"]) <= set(gold["acceptable_gold_skill_names"]) <= names
            write_row(gout,gold)
    assert len(ids) == 500
    testids = ids
    counts["test500"] = {"queries":len(ids),"with_image":images}
    print("Indexed corpus and test", counts, flush=True)
    for split in ("train","valid"):
        seen = set()
        with (work/f"{split}.jsonl").open("w",encoding="utf-8") as out:
            for r in rows(args.train_dir/f"mm_embedding_{split}.jsonl"):
                idx = int(r["source_sample_index"])
                assert idx not in testids and idx not in seen
                seen.add(idx)
                image = None
                if r.get("query_image"):
                    p = Path(r["query_image"])
                    image = f"query-images/{split}/{idx}{p.suffix}"
                    train_images[image] = p
                def skill(ref):
                    m = re.fullmatch(r"custom/skill-(\d+)",ref)
                    return by_index[int(m[1])]
                assert skill(r["positive_skill_id"]) == by_index[idx]
                write_row(out,{"sample_index":idx,"query_text":r["query"],"image":image,
                    "positive_skill_id":by_index[idx],"negative_skill_ids":[skill(s) for s in r["negative_skill_ids"]]})
        counts[split] = len(seen)
    export_eval_pool(root / "pools/skills_pool_summary_multimodal_v1.jsonl", work / "evaluation_skills.jsonl")
    parts = []
    for group, entries in [
        ("benchmark",[(p.name,p) for p in sorted(work.glob("*.jsonl")) if p.stem not in ("train","valid","evaluation_skills")]+sorted(query_images.items())),
        ("training",[(f"{s}.jsonl",work/f"{s}.jsonl") for s in ("train","valid")]+sorted(train_images.items())),
        ("cards",sorted(cards.items())),
        ("evaluation",[("evaluation_skills.jsonl",work/"evaluation_skills.jsonl")])]:
        print("Packing",group,len(entries),flush=True)
        parts.extend(archive(group,entries,output))
    (output/"manifest.json").write_text(json.dumps({"format":1,"counts":counts,"archives":parts},indent=2)+"\n")
    print("DONE",counts,len(parts),flush=True)


if __name__ == "__main__":
    main()

