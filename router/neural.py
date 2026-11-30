"""Full-pool Qwen3-VL retrieval and optional top-20 cross-encoder reranking."""
import argparse
import gc
from pathlib import Path
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from .inputs import card, image_file
from .io import keyed, rows, write_rows
from .inference import Qwen3VLForEmbedding, build_processor, card_to_model_input, encode
from .inference import build_pair, score_pairs


@torch.inference_mode()
def embeddings(model, processor, items, args, instruction):
    chunks = []
    for start in range(0, len(items), args.batch_size):
        batch = items[start:start+args.batch_size]
        chunk = encode(model, processor, batch, args.max_length, torch.device("cuda"), instruction)
        chunks.append(chunk.float().cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def run(args):
    pool = list(keyed(args.data/"skills.jsonl","skill_name").values())
    names = [s["skill_name"] for s in pool]
    docs = [card(args.data,s) for s in pool]
    queries = list(rows(args.data/f"queries-{args.split}.jsonl"))
    query_items = [{"text":q["query_text"][:args.max_query_chars], "image":image_file(args.data,q["image"])} for q in queries]
    doc_inst = "Represent this multimodal skill card for retrieval."
    query_inst = "Retrieve the most relevant SkillRouter skill for the user query."
    processor = build_processor(args.embedding)
    model = Qwen3VLForEmbedding.from_pretrained(args.embedding, torch_dtype=torch.bfloat16).to("cuda").eval()
    d = embeddings(model,processor,[card_to_model_input(s,doc_inst,args.max_schema_chars) for s in docs],args,doc_inst)
    q = embeddings(model,processor,query_items,args,query_inst)
    ranks = torch.topk(q @ d.T, k=min(50,len(pool)), dim=1).indices.tolist()
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    def predictions():
        return ({"sample_index":row["sample_index"],"ranked_skill_names":[names[j] for j in order]}
                for row,order in zip(queries,ranks))
    write_rows(args.out/"retrieval.jsonl",predictions())
    if args.reranker:
        processor = AutoProcessor.from_pretrained(args.reranker,padding_side="left")
        processor.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.reranker,torch_dtype=torch.bfloat16).to("cuda").eval()
        for qi, order in zip(query_items,ranks):
            row = {"query":qi["text"],"query_image":qi["image"]}
            front = order[:20]
            pairs = [build_pair(row,docs[j],args) for j in front]
            scores = []
            for start in range(0,len(pairs),args.batch_size):
                scores.extend(score_pairs(model,processor,pairs[start:start+args.batch_size],args,torch.device("cuda")).tolist())
            order[:len(front)] = [j for _,j in sorted(zip(scores,front),key=lambda x:-x[0])]
        write_rows(args.out/"reranked.jsonl",predictions())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--split",choices=["500","mini"],default="500")
    p.add_argument("--embedding",required=True)
    p.add_argument("--reranker")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--max-length",type=int,default=4096)
    p.add_argument("--max-schema-chars",type=int,default=8000)
    p.add_argument("--max-query-chars",type=int,default=2000)
    p.add_argument("--rerank-instruction",default="Given a user task query, judge whether the skill document is relevant and useful for solving the task.")
    run(p.parse_args())

