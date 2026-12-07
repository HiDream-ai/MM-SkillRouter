<div align="center">

# MM-SkillBench & MM-SkillRouter

### Benchmarking and Routing Multimodal Skills for Agents

**ACM Multimedia 2026 · AMI Workshop**

Siqi Wan<sup>1</sup>, Jingwen Chen<sup>2</sup>, Yehao Li<sup>2</sup>,<br>
Yingwei Pan<sup>2</sup>, Ting Yao<sup>2</sup>, Tao Mei<sup>2</sup>

<sup>1</sup> University of Science and Technology of China &nbsp; <sup>2</sup> HiDream.ai

[**Paper**](https://doi.org/10.1145/3841452.3841490) · [**Dataset**](#mm-skillbench) · [**Quick Start**](#quick-start) 

</div>

## Overview

**Which skill should an agent use for a request that includes visual context?**

MM-SkillBench studies skill selection from a large library of reusable agent capabilities. Each skill combines its original instructions with a **text summary**, a **structured schema**, and a **visual skill card**. Queries may contain text, screenshots, scanned documents, or other reference images.

MM-SkillRouter learns to match these requests to the relevant skills through two stages. **MMSR-Emb** retrieves candidates from the complete skill pool. **MMSR-Rank** jointly examines each query and its top-20 candidate skills to produce the final ranking.

<p align="center">
  <img src="assets/overview.png" width="680" alt="Overview of MM-SkillRouter, from skill documents and code to multimodal representations, bi-encoder retrieval, and cross-encoder reranking">
</p>

### Highlights

- **Skills with visual context.** Summaries, schemas, and cards describe a skill's intent, inputs, outputs, constraints, and execution structure.
- **Full-pool evaluation.** Every test query is evaluated against the same complete candidate library, with text and image evidence available on both sides.
- **A retrieve-and-rerank pipeline.** Multimodal bi-encoder retrieval provides candidate recall, followed by cross-encoder scoring for fine-grained query–skill matching.

## MM-SkillBench

### From raw skills to multimodal representations

The construction pipeline parses skill documents and code into a structured schema, produces a text summary and visual plan, generates candidate cards, and verifies their semantic coverage and faithfulness. Query synthesis adds visual inputs where the task calls for reference images.

<p align="center">
  <img src="assets/benchmark-construction.png" width="1000" alt="MM-SkillBench construction pipeline and an example skill represented by a summary, schema, and visual card">
</p>

### Dataset at a glance

The following statistics describe the archived data indexed by [`data/manifest.json`](data/manifest.json).

| Component | Size | Contents |
| --- | ---: | --- |
| Candidate skill library | 35,421 skills | Original instructions, generated summaries, structured schemas, and card references |
| Main evaluation set | 500 queries | 165 image-bearing queries and 335 text-only queries |
| Query languages | 371 English · 129 Chinese | The same labels and candidate pool across modalities |


### Data access

The [500 test queries](data/test/queries-500.jsonl) and [relevance judgments](data/test/qrels-500.jsonl) are included in this repository. 
| Resource | Location or status |
| --- | --- |
| Test queries and labels | [`data/test/`](data/test/) |
| Archive filenames, sizes, and SHA-256 hashes | [`data/manifest.json`](data/manifest.json) |
| Full archive download links | Pending publication |
| Final MMSR model checkpoints | Pending publication |


| Archive group | Extracted content |
| --- | --- |
| `benchmark` | `skills.jsonl`, `queries-500.jsonl`, `qrels-500.jsonl`, and test-query images |
| `cards` | Candidate and verified skill-card PNGs |
| `evaluation` | `evaluation_skills.jsonl`, preserving the original evaluation text and selected card |

The optional `training` group contains the archived training and validation data.

## Quick Start

### 1. Install

Use Python 3.10 or newer and an NVIDIA GPU with a compatible CUDA environment.

```bash
git clone https://github.com/HiDream-ai/MM-SkillRouter.git
cd MM-SkillRouter
python -m pip install -r requirements-model.txt
```

### 2. Prepare the benchmark


```bash
python scripts/unpack.py \
  --archives archives \
  --groups benchmark cards evaluation \
  --out datasets/mm
```

All image paths in the extracted records resolve from `datasets/mm/`. The dedicated router reads `retrieval_text` and `image_overview` from `evaluation_skills.jsonl`.

### 3. Retrieve candidate skills

Set `MMSR_EMB` to your local MMSR-Emb checkpoint directory.

```bash
export MMSR_EMB="/path/to/MMSR-Emb"

python scripts/evaluate_mmsr_emb.py \
  --data-dir datasets/mm \
  --model-path "$MMSR_EMB" \
  --output-root runs/retrieval \
  --batch-size 1
```

This entry point follows the dedicated MMSR evaluation pipeline from `SkillRouter-main`. It encodes multimodal queries and skills, ranks the full candidate pool, and saves the top 50 results per query.

### 4. Rerank the top 20

Set `MMSR_RANK` to your local MMSR-Rank checkpoint directory.

```bash
export MMSR_RANK="/path/to/MMSR-Rank"

python scripts/evaluate_multimodal_reranker_pairs.py \
  --data-dir datasets/mm \
  --source-root runs/retrieval \
  --model-path "$MMSR_RANK" \
  --output-root runs/reranking \
  --batch-size 1
```

The dedicated multimodal reranker jointly reads the query text and image with each candidate's evaluation text and skill card. Its output contains the reranked top 20. Add `--resume` to continue an interrupted run using the same data, checkpoints, and retrieval output.

## Evaluation

### Outputs

```text
runs/
├── retrieval/
│   ├── mmsr_run_manifest.json
│   └── results/mmsr_emb_correct/custom_multimodal_full/
│       ├── retrieval_predictions.jsonl
│       └── summary.json
└── reranking/
    └── results/ours/custom_multimodal_full/
        ├── pipeline_predictions.jsonl
        └── summary.json
```

Each prediction has a `query_id` and an ordered `topk` list. Entries in that list contain `rank`, `skill_id`, and `score`. For these evaluation outputs, `skill_id` is the versioned skill name used by the labels.

### Recompute scores

```bash
RETRIEVAL_DIR="runs/retrieval/results/mmsr_emb_correct/custom_multimodal_full"
RERANK_DIR="runs/reranking/results/ours/custom_multimodal_full"

python scripts/score_predictions.py \
  --data-dir datasets/mm \
  --predictions "$RETRIEVAL_DIR/retrieval_predictions.jsonl" \
  --stage retrieval

python scripts/score_predictions.py \
  --data-dir datasets/mm \
  --predictions "$RERANK_DIR/pipeline_predictions.jsonl" \
  --stage pipeline
```

The scorer aligns predictions and labels by query ID. Use `strict` for the primary result and `acceptable` to also credit reviewed alternative skills. The reported metrics include **Hit@1**, **MRR@10**, and **Recall@10/20/50**.

- **Hit@1** measures whether the first result is relevant.
- **MRR@10** averages the reciprocal rank of the first relevant result within the top 10.
- **Recall@K** averages the fraction of gold skills retrieved within the top K.

The final reranked list has 20 candidates, so its Recall@50 equals its Recall@20 under this evaluation script. Retrieval Recall@50 is computed from the full top-50 retrieval output.


## Repository Structure

```text
MM-SkillRouter/
├── data/
│   ├── manifest.json                    # Archive inventory and checksums
│   └── test/                            # 500 test queries and labels
├── evaluation/                          # Model inference and shared metrics
├── scripts/
│   ├── unpack.py                        # Verify and extract data archives
│   ├── evaluate_mmsr_emb.py              # Full-pool multimodal retrieval
│   ├── evaluate_multimodal_reranker_pairs.py
│   └── score_predictions.py             # Score saved predictions
└── skill2mmcard/                         # Skill parsing, visual planning, and card rendering
```

## Citation

If you use MM-SkillBench or MM-SkillRouter, please cite our paper.

```bibtex
@inproceedings{wan2026mmskillbench,
  author    = {Siqi Wan and Jingwen Chen and Yehao Li and Yingwei Pan and Ting Yao and Tao Mei},
  title     = {{MM-SkillBench} \& {MM-SkillRouter}: Benchmarking and Routing Multimodal Skills for Agents},
  booktitle = {The 1st International Workshop on Agentic Multimodal Intelligence: Models, Benchmarks, and Applications},
  year      = {2026},
  doi       = {10.1145/3841452.3841490}
}
```
