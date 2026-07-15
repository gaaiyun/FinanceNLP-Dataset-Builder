# FinanceNLP Dataset Builder

一个面向小型研究、课程实验和原型验证的金融文本数据集构建器。当前主路径把三件事连在一起：

1. 从 yfinance、RSS 或本地合成样本取得文本；
2. 用可声明的 schema 调用 LLM 生成结构化标签；
3. 保留来源元数据，并以确定性规则切分、导出数据集。

项目同时保留早期的 `FinanceNLPBuilder` 处理管线，但不会把占位实现写成已经可用的功能。

## 当前可用能力

| 能力 | 当前状态 |
| --- | --- |
| yfinance 新闻 | 支持当前嵌套 payload 与旧扁平格式；默认按 ticker/公司名过滤无关新闻 |
| RSS 2.0 | 使用标准库解析 `<item>`，不依赖 API key |
| 合成样本 | 固定 seed，可用于离线演示和测试，不可作为研究证据 |
| LLM 自定义标签 | 支持 OpenAI、Anthropic、DeepSeek；保留模型、schema、原记录和错误状态 |
| 标签约束 | 支持枚举、`str`、`list[str]`、`float[a-b]`、`int[a-b]` |
| 数据切分 | seed 固定、比例校验、全部样本恰好进入一个 split |
| 导出 | JSON、JSONL、CSV、Parquet、HuggingFace Dataset；嵌套 CSV 字段会展开 |
| v1 规则处理 | SimHash 去重、文本标准化、规则情感、简易实体和关键词提取 |

## 不能误解的边界

- `SEC EDGAR` 真实下载与解析尚未实现。旧代码曾生成虚假的财报占位记录；现在会明确抛出 `NotImplementedError`。
- Finnhub、NewsAPI、Twitter、Reddit 适配器仍在，但本轮没有做真实凭据集成测试，不能据此宣称稳定可用。
- LLM 路径由 mock 覆盖，尚未用真实付费请求做质量、成本和限流验证。模型标签必须经过抽样复核、校准和任务外测试。
- yfinance 是非正式 Yahoo 接口，没有 SLA。默认相关性过滤能去掉明显错配新闻，但也可能漏掉没有证券代码或公司名称的相关文章。
- RSS 解析器面向 RSS 2.0，不支持 Atom；URL 校验不能替代受控网络环境中的 SSRF 防护。

## 安装

完整安装：

```bash
python -m pip install -r requirements.txt
```

只使用免 key CLI 时可按需安装：

```bash
python -m pip install yfinance
```

LLM 标注再安装对应 SDK：

```bash
python -m pip install openai      # OpenAI 或 DeepSeek
python -m pip install anthropic   # Anthropic
```

API key 只通过环境变量提供，不写入数据集或仓库：

```text
OPENAI_API_KEY
DEEPSEEK_API_KEY
ANTHROPIC_API_KEY
```

## 快速开始

### 采集

```bash
# 离线查看数据格式
python __main__.py collect --source synthetic --max 5

# 抓取 AAPL 相关新闻；默认过滤 Yahoo 返回的泛市场新闻
python __main__.py collect --source yfinance --ticker AAPL --max 10 -o aapl.jsonl

# 如需保留 Yahoo 原始泛市场流，必须显式开启
python __main__.py collect --source yfinance --ticker AAPL --allow-unrelated --max 10

# RSS 2.0
python __main__.py collect --source rss \
  --url https://feeds.bloomberg.com/markets/news.rss --max 20 -o market.jsonl
```

真实数据源返回 0 条时，CLI 返回非零退出码，不生成看似成功的空数据集。

### 自定义标签

```bash
# 查看内置 schema
python __main__.py list-presets

# 使用 preset
python __main__.py label --input aapl.jsonl \
  --preset sentiment_3way --backend deepseek -o labeled.jsonl

# 自定义字段；schema-json 优先于 preset
python __main__.py label --input aapl.jsonl \
  --schema-json '{"sentiment":["positive","negative","neutral"],"event_type":["earnings","M&A","other"],"impact_score":"float[0-1]"}' \
  --schema-desc "金融新闻情绪、事件类型和影响强度" \
  --backend deepseek -o labeled.jsonl
```

输出不会丢掉输入来源。每条记录包含：

```json
{
  "text": "...",
  "labels": {"sentiment": "positive", "impact_score": 0.75},
  "backend": "llm:deepseek",
  "model": "deepseek-chat",
  "schema": {"sentiment": ["positive", "negative", "neutral"], "impact_score": "float[0-1]"},
  "metadata": {"source": "yfinance:Reuters", "url": "https://...", "ticker": "AAPL"},
  "error": null
}
```

某条 LLM 输出解析失败时，批处理保留该条及错误状态，并返回非零退出码；不会静默丢弃。

### 一条龙

```bash
python __main__.py pipeline --source synthetic --max 6 \
  --preset event_type --backend deepseek -o dataset.jsonl
```

临时采集文件在流程结束后自动删除。

## Python 接口

```python
from scripts.free_sources import fetch_yfinance_news
from scripts.llm_labeler import LabelScheme, LLMClient, LLMLabeler

records = fetch_yfinance_news("AAPL", max_items=20)
scheme = LabelScheme(
    fields={
        "sentiment": ["positive", "negative", "neutral"],
        "event_type": ["earnings", "M&A", "regulatory", "product", "macro", "other"],
        "impact_score": "float[0-1]",
    },
    description="金融新闻事件标注",
)
labeler = LLMLabeler(LLMClient(backend="deepseek"))
labeled = labeler.label_records([record.to_dict() for record in records], scheme)
```

早期处理管线仍可用于规则清洗与导出：

```python
from __init__ import FinanceNLPBuilder

builder = FinanceNLPBuilder(language="en", sentiment_model="rules")
news = builder.collect_news(["AAPL"], sources=["yahoo"])
clean = builder.clean_and_label(news, tasks=["dedup", "normalize", "sentiment"])
builder.export_dataset(clean, filename="aapl_news", split={"train": 0.8, "test": 0.2})
```

## 测试与验证

```bash
# 当前主测试集
python -m pytest

# 早期 unittest 回归
python tests.py

# 轻量 smoke
python test_simple.py

# 真实网络 smoke；结果随 Yahoo 状态变化
python __main__.py collect --source yfinance --ticker AAPL --max 3
```

2026-07-16 本地验证：53 个 pytest、14 个早期单元测试和轻量 smoke 通过；真实 AAPL 请求返回 3 条经过相关性过滤的新闻。CI 只运行不需要网络或密钥的测试。

## 研究使用建议

1. 保存原始抓取结果、抓取时间、URL 和 `source_id`，不要只保存标签。
2. 在 split 前按 URL、来源 ID 和文本相似度去重，避免数据泄漏。
3. 固定 split seed，并把 schema、模型名和提示词版本写入产物。
4. 对 LLM 标签做双人或规则抽样复核；连续分数需要校准，token 置信度不等于现实概率。
5. 报告空值、解析失败、来源覆盖和过滤比例，不能只报告最终样本量。

## License

[MIT](LICENSE)
