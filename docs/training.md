# Training with the portable snapshot

The archived training split contains **34,221 train** and **697 validation** queries. The compact files refer to candidates by ID so the same skill card is stored once. The following commands expand those IDs into the format used by the provided trainers. Run from the repository root on Linux with Python 3.10+, CUDA and the dependencies in `requirements-model.txt`. Set `EMBED_BASE` and `RANK_BASE` to compatible Qwen3-VL embedding and yes/no reranking checkpoint directories.

```bash
python scripts/unpack.py --archives archives --out datasets/training
python -m router.materialize --data datasets/training --out runs/trainer-input
```

Materialization writes machine-local absolute image paths into `runs/trainer-input`. Regenerate these files after moving the dataset.

## Bi-encoder

The retriever uses the query text and optional image, the positive skill, explicit negatives, and in-batch negatives with an InfoNCE objective. This example consumes up to eight archived negatives and retains variable-length lists. `NPROC_PER_NODE` sets the number of GPUs. Adjust batch size and gradient accumulation for your hardware.

```bash
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" -m router.train_embedding \
  --model_name_or_path "$EMBED_BASE" --train_file runs/trainer-input/train.jsonl \
  --valid_file runs/trainer-input/valid.jsonl --output_dir runs/mmsr-emb \
  --epochs 1 --bf16 --gradient_checkpointing --batch_size 1 \
  --negatives_per_query 8 --negative_policy allow_variable
```

## Cross-encoder

The reranker assigns a relevance score from the yes/no logits for each query–candidate pair. Its listwise cross-entropy compares the positive to the supplied negatives. The runnable command below uses the negatives already distributed with the split.

```bash
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" -m router.train_reranker \
  --model_name_or_path "$RANK_BASE" --train_file runs/trainer-input/train.jsonl \
  --valid_file runs/trainer-input/valid.jsonl --output_dir runs/mmsr-rank \
  --negatives_per_query 4 --batch_size 1 --bf16
```

For the paper's mined-candidate protocol, generate retrieval rankings on the **training queries** with the trained bi-encoder, construct the labeled top-20 lists, and format the examples with `query`, `query_image`, `positive_multimodal` and `negative_multimodals`. The supplied training export contains the archived explicit negatives and does not include the paper's exact mined lists or final model weights. Historical paper scores are listed in the README. The commands here describe training on this release.

