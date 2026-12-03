# Business Entity Resolution: V2 (team Legion)

Pipeline: **normalise → multi-channel inverted-index retrieval (V1 keys + rare-token combinations +
empty-address keys) → full-competition two-stage LightGBM → expected-F0.5 subset selection with the
one-owner rule.** No external data, APIs, geocoders or hosted LLMs. The matching model is LightGBM (MIT).
Everything runs offline on CPU (12 cores, 32 GB RAM, Windows 11, CPython 3.14).

## What changed from V1 (all measured on out-of-fold validation)
| Change | Why | Effect |
|---|---|---|
| Full-competition training | V1 built candidates only for the 500k training S1, so each record had ~3.1 competing S1 instead of ~8.9 at test time. Competition features and the one-owner rule were learned in the wrong regime. | validation now tracks the test setting |
| Rare-token + empty-address retrieval channels | V1 took the *first* N tokens (order-dependent), and records without an address were unreachable | candidate recall 0.943 → 0.967 |
| Near-number, name-shape, generator-score, sibling-support, within-source-rank features | Phase-1 error analysis | |
| Expected-F0.5 subset selection | optimises the per-entity metric directly | +0.0008 over the best threshold |

## Environment
`pip install -r requirements.txt` (polars, numpy, lightgbm, rapidfuzz, anyascii). Keep the artefact
directories on a short path on Windows (260-character limit).

## Exact reproduction (from `student_resource/`)
```bash
SRC=code/business_entity_resolution/src
A=C:/tmp/erart        # V1-level caches (normalised parquet, V1 index, V1 blocking)
B=C:/tmp/erart_v2     # V2 caches
# 1. normalise all six files once
python $SRC/prep.py --data-dir dataset --art-dir $A
# 2. V1 inverted index + V1 blocking caches (train 500k S1 and test). The V1 models trained here
#    are only used as a reference score; V2 does not use their predictions.
python $SRC/run_pipeline.py train   --data-dir dataset --art-dir $A --train-s1 500000
python $SRC/run_pipeline.py predict --data-dir dataset --art-dir $A --out-dir output_v1
# 3. full-competition candidates + features for ALL 2.2M train S1 (rare/empty indexes are built on demand)
python $SRC/train_fc.py --v1-dir $A --v2-dir $B/fc --idx-dir $B --data-dir dataset --features-only
# 4. train + validate V2 (200k validation S1, 3-fold GroupKFold by S1; decision layer chosen on OOF)
python $SRC/v2_final.py train   --v1-dir $A --v2-dir $B/final --idx-dir $B --fc-dir $B/fc --data-dir dataset --val-n 200000
# 5. test inference -> output/matching_results.tsv + output/candidate_pairs.tsv
python $SRC/v2_final.py predict --v1-dir $A --v2-dir $B/final --idx-dir $B --data-dir dataset --out-dir output
# 6. official validator + extra checks
python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test --check-ids
python $SRC/verify_outputs.py output dataset/test
```
Every expensive step writes parquet checkpoints, so a rerun resumes where it stopped.
`models/` in this package contains the exact trained boosters (`stage1.txt`, `stage2.txt`) and
`train_report.json` (feature lists, decision rule, full validation report).

## Source layout
| File | Role |
|---|---|
| `normalize.py`, `prep.py` | canonicalisation, Indic → Latin transliteration (anyascii), phonetic skeleton; parquet cache |
| `blocking.py` | V1 chunked inverted index (single + combination keys) |
| `blocking_v2.py` | rare-token and empty-address key families (checkpointed) |
| `features.py`, `features_v2.py` | pairwise, context, stage-2 collective, sibling and within-source features |
| `run_pipeline.py` | V1 pipeline (index/blocking caches, shared helpers) |
| `run_v2.py`, `train_fc.py` | V2 candidate union, full-competition features |
| `v2_final.py` | V2 training/validation/decision layer and test inference (**entry point**) |
| `metrics.py` | exact macro-F0.5 (singletons included) |
| `verify_outputs.py` | independent submission checks |
