from __future__ import annotations

import csv

import pytest

from data_collector import DataCollector
from dataset_builder import DatasetBuilder
from scripts.free_sources import NewsSample


def test_split_is_deterministic_and_complete(tmp_path):
    builder = DatasetBuilder(output_dir=str(tmp_path), random_seed=7)
    data = [{"id": i} for i in range(20)]
    split = {"train": 0.7, "validation": 0.2, "holdout": 0.1}

    first = builder._split_data(data, split)
    second = builder._split_data(data, split)

    assert first == second
    assert sum(map(len, first.values())) == len(data)
    assert {row["id"] for rows in first.values() for row in rows} == set(range(20))


def test_split_rejects_invalid_ratios(tmp_path):
    builder = DatasetBuilder(output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="之和"):
        builder._split_data([{"id": 1}], {"train": 0.8, "test": 0.3})


def test_csv_export_flattens_nested_fields(tmp_path):
    builder = DatasetBuilder(output_dir=str(tmp_path), compress=False)
    path = builder._export_csv(
        [{"id": "x", "labels": {"sentiment": "positive"}, "symbols": ["AAPL"]}],
        "nested",
    )
    with open(path, encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["labels_sentiment"] == "positive"
    assert row["symbols"] == '["AAPL"]'


def test_v1_yahoo_adapter_uses_current_source_and_preserves_provenance(monkeypatch):
    sample = NewsSample(
        title="Apple earnings",
        text="Apple reported record revenue.",
        source="yfinance:Reuters",
        url="https://example.com/apple",
        published_at="2026-07-15T10:00:00Z",
        ticker="AAPL",
        source_id="article-1",
    )
    monkeypatch.setattr(
        "scripts.free_sources.fetch_yfinance_news", lambda *args, **kwargs: [sample]
    )
    collector = DataCollector(language="en", news_sources=["yahoo"])
    rows = collector.collect_financial_news(["AAPL"], source="yahoo")
    assert rows[0]["content"] == sample.text
    assert rows[0]["url"] == sample.url
    assert rows[0]["publisher"] == "Reuters"


def test_sec_adapter_refuses_to_emit_placeholder_filings():
    collector = DataCollector(language="en")
    with pytest.raises(NotImplementedError, match="真实采集尚未实现"):
        collector.collect_earnings_reports(["AAPL"])
