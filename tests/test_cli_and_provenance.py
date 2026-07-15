from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from scripts.llm_labeler import LabelScheme, LLMClient, LLMLabeler, _parse_labels


_CLI_SPEC = importlib.util.spec_from_file_location(
    "finance_nlp_cli", Path(__file__).resolve().parents[1] / "__main__.py"
)
assert _CLI_SPEC and _CLI_SPEC.loader
_CLI = importlib.util.module_from_spec(_CLI_SPEC)
_CLI_SPEC.loader.exec_module(_CLI)
cmd_collect = _CLI.cmd_collect


def test_yfinance_empty_result_is_not_reported_as_success(monkeypatch):
    monkeypatch.setattr("scripts.free_sources.fetch_yfinance_news", lambda *a, **k: [])
    args = argparse.Namespace(source="yfinance", ticker="AAPL", url=None, max=3,
                              seed=42, output=None, allow_unrelated=False)
    assert cmd_collect(args) == 4


def test_float_range_is_enforced():
    scheme = LabelScheme(fields={"confidence": "float[0-1]"})
    assert _parse_labels('{"confidence": 0.8}', scheme)["confidence"] == 0.8
    assert _parse_labels('{"confidence": 1.8}', scheme)["confidence"] is None


def test_invalid_schema_is_rejected():
    try:
        LabelScheme(fields={"bad field": "anything"})
    except ValueError:
        return
    raise AssertionError("invalid schema accepted")


def test_label_records_preserves_source_metadata():
    client = LLMClient(backend="deepseek", api_key="test")
    client.chat = lambda *a, **k: '{"sentiment": "positive"}'
    labeler = LLMLabeler(client)
    scheme = LabelScheme(fields={"sentiment": ["positive", "negative", "neutral"]})
    result = labeler.label_records(
        [{"text": "Apple beats estimates", "source": "rss:example.com", "url": "https://example.com/1"}],
        scheme,
    )[0].to_dict()
    assert result["metadata"]["source"] == "rss:example.com"
    assert result["metadata"]["url"] == "https://example.com/1"
    assert result["model"] == "deepseek-chat"


def test_custom_schema_takes_precedence_over_preset(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    source.write_text('{"text":"Apple beats estimates","source":"unit"}\n', encoding="utf-8")
    output = tmp_path / "labeled.jsonl"
    monkeypatch.setattr(LLMClient, "is_available", lambda self: True)
    monkeypatch.setattr(
        LLMClient, "chat", lambda *args, **kwargs: '{"confidence": 0.75}'
    )
    args = argparse.Namespace(
        input=str(source),
        preset="sentiment_3way",
        schema_json='{"confidence":"float[0-1]"}',
        schema_desc="",
        backend="deepseek",
        output=str(output),
    )
    assert _CLI.cmd_label(args) == 0
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["labels"] == {"confidence": 0.75}
