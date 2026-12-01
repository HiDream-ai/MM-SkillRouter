# MM-SkillBench & MM-SkillRouter

MM-SkillBench & MM-SkillRouter: Benchmarking and Routing
Multimodal Skills for Agents [ACMMM AMI Workshop 2026]
Siqi Wan, Jingwen Chen, Yehao Li, Yingwei Pan, Ting Yao, and Tao Mei

[Paper](https://doi.org/10.1145/3841452.3841490) · [Dataset guide](docs/data.md)

MM-SkillBench pairs user requests and optional reference images with a searchable library of agent skills. Each skill includes its original instructions, a text summary, a structured schema and visual cards. MM-SkillRouter recalls skills with the MMSR-Emb bi-encoder and then reranks the top 20 candidates with the MMSR-Rank cross-encoder.


## Benchmark

| Component | Size | What it contains |
| --- | ---: | --- |
| Candidate pool | 34,421 skills | Original skill text, summary, structured schema, and visual skill card |
| Main test | 500 queries | 165 with a reference image and 335 text-only queries. Includes 371 English and 129 Chinese queries |


## Evaluate MM-SkillRouter

Place the ZIP assets listed in `data/manifest.json` in `archives/`. 
```bash
python -m pip install -r requirements-model.txt
python scripts/unpack.py --archives archives \
  --groups benchmark cards evaluation --out datasets/mm
python scripts/evaluate_mmsr_emb.py --data-dir datasets/mm \
  --model-path "$MMSR_EMB" --output-root runs/retrieval --batch-size 1
python scripts/evaluate_multimodal_reranker_pairs.py --data-dir datasets/mm \
  --source-root runs/retrieval --model-path "$MMSR_RANK" \
  --output-root runs/reranking --batch-size 1
```



### Score predictions

```bash
python scripts/score_predictions.py --data-dir datasets/mm \
  --predictions runs/retrieval/results/mmsr_emb_correct/custom_multimodal_full/retrieval_predictions.jsonl \
  --stage retrieval
python scripts/score_predictions.py --data-dir datasets/mm \
  --predictions runs/reranking/results/ours/custom_multimodal_full/pipeline_predictions.jsonl \
  --stage pipeline
```


## Citation

```bibtex
@inproceedings{wan2026mmskillbench,
  author    = {Siqi Wan and Jingwen Chen and Yehao Li and Yingwei Pan and Ting Yao and Tao Mei},
  title     = {{MM-SkillBench} \& {MM-SkillRouter}: Benchmarking and Routing Multimodal Skills for Agents},
  booktitle = {The 1st International Workshop on Agentic Multimodal Intelligence: Models, Benchmarks, and Applications},
  year      = {2026},
  doi       = {10.1145/3841452.3841490}
}
```

