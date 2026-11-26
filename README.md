---
title: FinBrief
emoji: 📊
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
short_description: Summarize long financial reports and ask them questions
---

# FinBrief

Turn a long financial report into a one-page brief, then ask it questions.

Upload an annual report, earnings release or research note (PDF or TXT) or paste the text. FinBrief:

- **Summarizes** it into a headline, key numbers, drivers, risks and outlook (map-reduce over the whole document, so a 10,000-word report still fits).
- **Answers questions** using only what the report says. Each question retrieves the most relevant sections by embedding similarity, and the answer cites the section it used.
- **Explains finance terms** (with an LLM token set) when no report is loaded, e.g. "What is EBITDA margin?"

This is a public rebuild of the GenAI prototype I built during my Finlatics internship (Jun–Jul 2025).

## How it works

| Step | Model |
|---|---|
| Retrieval embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Summaries and answers, with `HF_TOKEN` set | `Qwen/Qwen2.5-7B-Instruct` via Hugging Face Inference Providers (change with the `LLM_MODEL` variable) |
| Summaries, no token | `sshleifer/distilbart-cnn-12-6` (local CPU) |
| Answers, no token | `deepset/roberta-base-squad2`, extractive (local CPU) |

The app runs without any key on the free CPU tier. Adding an `HF_TOKEN` secret switches it to the instruct LLM, which gives structured briefs and better answers.

## Run locally

```bash
pip install gradio==6.32.0 -r requirements.txt
python app.py
```

A fictional sample report (`sample_report.txt`) is included for the demo. Not investment advice.
