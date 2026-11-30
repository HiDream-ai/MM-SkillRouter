# MM-SkillBench & MM-SkillRouter

MM-SkillBench & MM-SkillRouter: Benchmarking and Routing
Multimodal Skills for Agents [ACMMM AMI Workshop 2026]
Siqi Wan, Jingwen Chen, Yehao Li, Yingwei Pan, Ting Yao, and Tao Mei

[Paper](https://doi.org/10.1145/3841452.3841490) · [Dataset guide](docs/data.md)

Given a user request and an optional reference image, which skill should an agent load? **MM-SkillBench** pairs routing queries with a searchable collection of agent skills. Each skill has its original instructions, a text summary, a structured schema, and visual cards that describe when and how to use it. **MM-SkillRouter** first recalls candidate skills with the MMSR-Emb bi-encoder, then scores each of the top 20 query–skill pairs with the MMSR-Rank cross-encoder.


## Benchmark

| Component | Size | What it contains |
| --- | ---: | --- |
| Candidate pool | 34,421 skills | Original skill text, summary, structured schema, and visual skill card |
| Main test | 500 queries | 165 with a reference image and 335 text-only queries. Includes 371 English and 129 Chinese queries |



## Evaluation

Place the ZIP assets listed in `data/manifest.json` in `archives/`. 

```bash
python scripts/unpack.py --archives archives --groups benchmark --out datasets/bench
python -m router.score --data datasets/bench --split 500 --predictions runs/score-500.jsonl
```

### Run a multimodal router


```bash
python -m pip install -r requirements-model.txt
python scripts/unpack.py --archives archives --groups benchmark cards --out datasets/mm
python -m router.score --data datasets/mm --split 500 --predictions runs/mm-500/retrieval.jsonl
python -m router.score --data datasets/mm --split 500 --predictions runs/mm-500/reranked.jsonl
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

