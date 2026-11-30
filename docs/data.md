# Data guide

## Get the snapshot

The full data are staged as independently extractable ZIP shards. Use the asset names in [manifest.json](../data/manifest.json) to match the snapshot. The manifest identifies every shard by size and SHA-256. Copy the required shards into one directory and run the unpack command in the [README](../README.md#evaluate-on-the-full-test). All shards in each requested group are required. The repository includes the actual [500-query test tables](../data/test/) and [mini fixture](../examples/mini/) for inspection before obtaining the archives.

| Group | Contents after extraction | Required for |
| --- | --- | --- |
| `benchmark` | `skills.jsonl`, `queries-500.jsonl`, `qrels-500.jsonl`, `query-images/test/` | Full-pool text retrieval and scoring |
| `cards` | `cards/<skill_id>/*.png` | Multimodal skill representations |
| `training` | `train.jsonl`, `valid.jsonl`, `query-images/{train,valid}/` | Training and validation, together with the other two groups |

Paths inside records resolve from the extracted dataset root. ZIPs contain ordinary data files. UTF-8 JSONL stores one object per line. Full-size images can be used directly with the relative path in each row.

## Candidate skills

`skill_id` is the stable internal identifier used for training joins. `skill_name` is the original folder name including version and is used for scoring. `sample_index` identifies the source row. `skill_body` preserves the raw skill document, `skill_summary` contains the generated synopsis, and `skill_schema` includes fields such as intents, inputs, outputs, constraints and error modes. `cards` lists the five candidate images. `selected_cards` preserves verification order. The original skill software packages, auxiliary scripts and historical generation logs are outside this portable retrieval export.

## Training and test splits

`train.jsonl` and `valid.jsonl` export the full multimodal `setting3_summary_mmquery_full` split from `four_settings_decontam_v2`. Each record has a query, an optional image, one positive skill ID and the source negative IDs in order. The released negative lists reflect the archived training files. The paper describes ten mined negatives per query and reranker training on top-20 candidate lists.

The main test evaluates 500 queries against the full skill pool. To run image ablations, keep the query IDs, qrels and pool fixed. Select rows with non-null `image` to obtain the 165 image-bearing queries. Set the query image to null for a matched text ablation. To measure the 335 naturally text-only queries, select rows whose image was originally null. For subset scoring, filter both queries and qrels by the same IDs and supply one prediction for every retained ID.

The prior audit found zero shared source IDs, normalized query strings or identical query-image bytes between the exported train/valid version and the 500-query test. The full train and valid splits share two normalized query strings and one image hash with each other. The full training split has 19 groups of repeated normalized text (35 extra rows). A shared candidate document is expected in full-pool retrieval. The snapshot retains these splits for comparability.

## Scoring

Query inputs contain `sample_index`, `query_text` and `image`. Ground truth is stored separately. Strict scoring uses `strict_gold_skill_names`; the optional acceptable score also credits reviewed alternative skills in `acceptable_gold_skill_names`. For either policy, take the rank of the first relevant skill. Hit@1 tests rank 1, MRR@10 averages reciprocal rank with zero beyond position 10, and R@K is the fraction of queries with a relevant skill within K. Every test query is in the denominator. Alternative suggestions awaiting review are excluded from both policies.

For example, a valid prediction for the four-skill mini pool is

```json
{"sample_index":7296,"ranked_skill_names":["wienerlinien-1.0.0","postgresql-db-1.0.3","split-pdf-by-pages-1.0.0","food-order-1.0.0"]}
```

## Provenance

The export reads the organized ClawHub-derived skill corpus, the existing verified card selections, the multimodal multi-gold test tables, and the audited training split. The exporter is available in [export_data.py](../scripts/export_data.py). Skill documents retain their source text and notices. Source-specific terms apply to third-party content. The accompanying paper identifies its own publication license separately.

