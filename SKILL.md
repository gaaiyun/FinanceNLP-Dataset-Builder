---
name: finance-nlp-dataset-builder
description: Collect small financial text corpora from yfinance, RSS, or synthetic fixtures; apply schema-constrained LLM labels; preserve provenance; and export reproducible datasets.
---

# FinanceNLP Dataset Builder

Use this skill when the task is to build or inspect a small financial NLP dataset with explicit source metadata and a reproducible label schema.

## Preferred workflow

1. Define the research unit first: news article, filing section, social post, or sentence.
2. Collect raw records with `title`, `text`, `source`, `url`, `published_at`, `ticker`, and `source_id` where available.
3. Reject a real source that returns zero records. Do not replace it with synthetic data unless the output is clearly marked as a demo.
4. Deduplicate before splitting. Keep the raw record and provenance fields.
5. Declare the label schema with enums or supported scalar constraints.
6. Run LLM labeling with the chosen backend and retain model, schema, metadata, and per-record errors.
7. Sample-review labels before using them in a model or paper.
8. Split with a fixed seed and verify that every record appears in exactly one split.

## Commands

```bash
python __main__.py collect --source yfinance --ticker AAPL --max 20 -o raw.jsonl
python __main__.py label --input raw.jsonl \
  --schema-json '{"sentiment":["positive","negative","neutral"],"impact":"float[0-1]"}' \
  --backend deepseek -o labeled.jsonl
python -m pytest
```

yfinance output is filtered by ticker/company-name relevance by default. Use `--allow-unrelated` only when the task explicitly needs Yahoo's broader market feed.

## Supported schema values

- enum: `['positive', 'negative', 'neutral']`
- string: `str`
- string list: `list[str]`
- bounded float: `float[0-1]`
- bounded integer: `int[1-5]`

Out-of-range numeric values become `null`. Invalid enum values become `null`. A malformed LLM response is preserved as an error record instead of being silently discarded.

## Evidence boundaries

- yfinance and RSS are retrieval sources, not ground truth.
- Synthetic samples are test fixtures, not research observations.
- LLM output is not a validated label until reviewed or benchmarked.
- `SEC EDGAR` collection is not implemented. The code intentionally refuses to emit the old placeholder filings.
- Finnhub, NewsAPI, Twitter, and Reddit adapters require credentials and have not been live integration-tested in the current version.
- The RSS parser supports RSS 2.0 `<item>` feeds, not Atom.

## Completion checks

- Nonempty real-source result or explicit failure.
- Source URL/ID retained through labeling and export.
- No credentials written into JSONL, logs, or Git.
- Schema and model recorded with every labeled sample.
- Deterministic split and no record loss.
- `python -m pytest`, `python tests.py`, and `python test_simple.py` pass.
