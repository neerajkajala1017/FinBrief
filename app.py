"""
FinBrief — a financial report summarizer and Q&A chatbot built on Hugging Face models.

Public rebuild of the GenAI prototype from my Finlatics internship (Jun–Jul 2025).

How it works
- Load a report (PDF, TXT or pasted text). It is cleaned and split into chunks.
- Summarize: map-reduce. Each chunk is summarized, then the notes are combined
  into one brief (headline, key numbers, drivers, risks, outlook).
- Chat: each question is embedded, the closest chunks are retrieved, and the
  answer is generated only from those chunks, with the sections it used.

Two engines
- If an HF_TOKEN secret is set, an instruct LLM is called through Hugging Face
  Inference Providers (default: Qwen/Qwen2.5-7B-Instruct).
- Without a token, everything runs on small local CPU models: DistilBART for
  summaries and RoBERTa-SQuAD2 for extractive answers.
"""

import os
import re
import time
from functools import lru_cache

import gradio as gr
import numpy as np
from pypdf import PdfReader

HF_TOKEN = os.getenv("HF_TOKEN")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
SUM_MODEL = "sshleifer/distilbart-cnn-12-6"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QA_MODEL = "deepset/roberta-base-squad2"

CHUNK_WORDS = 350          # retrieval chunk size
SUM_CHUNK_WORDS_LOCAL = 650  # fits DistilBART's 1024-token window
SUM_CHUNK_WORDS_LLM = 2500
TOP_K = 4
MAX_WORDS = 60_000

SAMPLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_report.txt")


# ---------------------------------------------------------------- text handling

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)         # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)         # keep paragraph breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)     # single newlines are wraps
    return text.strip()


def read_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_words(text: str, size: int) -> list[str]:
    """Group paragraphs into chunks of about `size` words without splitting sentences."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces = []
    for p in paras:  # break very long paragraphs at sentence boundaries
        if len(p.split()) <= size:
            pieces.append(p)
            continue
        buf = []
        for s in re.split(r"(?<=[.!?])\s+", p):
            if buf and len(" ".join(buf + [s]).split()) > size:
                pieces.append(" ".join(buf))
                buf = []
            buf.append(s)
        if buf:
            pieces.append(" ".join(buf))

    chunks, cur, n = [], [], 0
    for p in pieces:
        w = len(p.split())
        if cur and n + w > size:
            chunks.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


# ---------------------------------------------------------------- models (lazy)

@lru_cache(maxsize=1)
def llm_client():
    if not HF_TOKEN:
        return None
    from huggingface_hub import InferenceClient
    return InferenceClient(model=LLM_MODEL, token=HF_TOKEN)


def llm(messages, max_tokens=600) -> str:
    out = llm_client().chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.2)
    return out.choices[0].message.content.strip()


@lru_cache(maxsize=1)
def embedder():
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    model = AutoModel.from_pretrained(EMB_MODEL).eval()

    def embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), 32):
            batch = tok(texts[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vecs.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        return np.vstack(vecs)

    return embed


@lru_cache(maxsize=1)
def summarizer():
    """Returns summarize(text, max_len, min_len) -> str using DistilBART directly
    (transformers 5 removed the summarization pipeline)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SUM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(SUM_MODEL).eval()

    def summarize_text(text: str, max_len: int = 110, min_len: int = 30) -> str:
        batch = tok(text, truncation=True, max_length=1024, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(**batch, max_length=max_len, min_length=min_len,
                                 num_beams=4, no_repeat_ngram_size=3, early_stopping=True)
        return tok.decode(ids[0], skip_special_tokens=True).strip()

    return summarize_text


@lru_cache(maxsize=1)
def qa_model():
    """Returns qa(question, context) -> {answer, score} using RoBERTa-SQuAD2 directly
    (transformers 5 removed the question-answering pipeline)."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QA_MODEL)
    model = AutoModelForQuestionAnswering.from_pretrained(QA_MODEL).eval()

    def qa(question: str, context: str) -> dict:
        enc = tok(question, context, truncation="only_second", max_length=512, stride=128,
                  return_overflowing_tokens=True, return_offsets_mapping=True,
                  padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        with torch.no_grad():
            out = model(**enc)
        best = {"answer": "", "score": 0.0}
        for w in range(enc["input_ids"].shape[0]):
            seq_ids = enc.sequence_ids(w)
            start = torch.softmax(out.start_logits[w], -1)
            end = torch.softmax(out.end_logits[w], -1)
            ctx = [i for i, s in enumerate(seq_ids) if s == 1]
            if not ctx:
                continue
            lo, hi = ctx[0], ctx[-1]
            s_top = torch.topk(start[lo:hi + 1], k=min(20, hi - lo + 1)).indices + lo
            e_top = torch.topk(end[lo:hi + 1], k=min(20, hi - lo + 1)).indices + lo
            for s in s_top.tolist():
                for e in e_top.tolist():
                    if e < s or e - s > 40:
                        continue
                    score = float(start[s] * end[e])
                    if score > best["score"]:
                        a, b = offsets[w][s][0].item(), offsets[w][e][1].item()
                        best = {"answer": context[a:b], "score": score}
        return best

    return qa


def engine_label() -> str:
    if HF_TOKEN:
        return f"LLM via Hugging Face Inference (`{LLM_MODEL}`)"
    return "local CPU models (DistilBART + RoBERTa-SQuAD2)"


# ---------------------------------------------------------------- core features

def load_report(file, pasted: str, progress=gr.Progress()):
    progress(0.1, desc="Reading report")
    if file is not None:
        path = file if isinstance(file, str) else file.name
        try:
            raw, name = read_file(path), os.path.basename(path)
        except Exception as e:
            return None, f"Could not read that file: {e}"
    elif pasted and pasted.strip():
        raw, name = pasted, "Pasted text"
    else:
        return None, "Upload a PDF or TXT file, paste some text, or click **Try the sample report**."

    text = clean_text(raw)
    words = len(text.split())
    if words < 60:
        return None, ("Found almost no text. If this is a scanned PDF, it has no text layer. "
                      "Try a text-based PDF or paste the text instead.")
    note = ""
    if words > MAX_WORDS:
        text = " ".join(text.split()[:MAX_WORDS])
        note = f" Only the first {MAX_WORDS:,} words were loaded."
        words = MAX_WORDS

    chunks = chunk_words(text, CHUNK_WORDS)
    progress(0.4, desc="Indexing sections")
    vecs = embedder()(chunks)
    doc = {"name": name, "text": text, "chunks": chunks, "vecs": vecs, "words": words}
    status = (f"**Loaded:** {name} · {words:,} words · {len(chunks)} sections indexed.{note}\n\n"
              f"Engine: {engine_label()}")
    return doc, status


def load_sample(progress=gr.Progress()):
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        sample = f.read()
    # the first paragraph is a "this is fictional" note for readers; don't index it
    body = sample.split("\n\n", 1)[1] if sample.startswith("NOTE:") else sample
    doc, status = load_report(None, body, progress)
    if doc:
        doc["name"] = "Sample report (fictional company)"
        status = status.replace("Pasted text", doc["name"])
    return doc, status, sample


SUMMARY_FORMAT = """## Headline
One sentence on how the period went.

## Key numbers
- 4 to 6 bullets with the most important figures, each with its change vs the prior period where given.

## What drove it
- 2 to 4 bullets.

## Risks and concerns
- 2 to 4 bullets.

## Outlook
- 1 to 3 bullets on guidance or plans."""


def summarize(doc, progress=gr.Progress()):
    if not doc:
        return "Load a report first."
    t0 = time.time()
    if HF_TOKEN:
        try:
            parts = chunk_words(doc["text"], SUM_CHUNK_WORDS_LLM)
            notes = []
            for i, part in enumerate(parts):
                progress((i + 1) / (len(parts) + 1), desc=f"Reading part {i + 1} of {len(parts)}")
                notes.append(llm([
                    {"role": "system", "content": "You are a financial analyst. Extract facts faithfully. Never invent numbers."},
                    {"role": "user", "content": "From this part of a financial report, list the key facts as terse bullets: "
                                                "figures with units and period-on-period changes, drivers, risks, guidance.\n\n" + part},
                ], max_tokens=500))
            progress(0.95, desc="Writing the brief")
            brief = llm([
                {"role": "system", "content": "You are a financial analyst writing a one-page brief for a busy reader. "
                                              "Use only the notes given. Never invent numbers. Be concise."},
                {"role": "user", "content": f"Notes from a {doc['words']:,}-word report:\n\n" + "\n\n".join(notes)
                                            + "\n\nWrite the brief in exactly this Markdown format:\n\n" + SUMMARY_FORMAT},
            ], max_tokens=700)
            return brief + f"\n\n---\n*{doc['words']:,} words → brief in {time.time() - t0:.1f}s · {engine_label()}*"
        except Exception as e:
            fallback = f"\n\n*(LLM call failed: {e}. Used local models instead.)*"
    else:
        fallback = ""

    summ = summarizer()
    parts = chunk_words(doc["text"], SUM_CHUNK_WORDS_LOCAL)
    notes = []
    for i, part in enumerate(parts):
        progress((i + 1) / (len(parts) + 1), desc=f"Summarizing part {i + 1} of {len(parts)}")
        notes.append(summ(part, 110, 30))
    if len(parts) > 1:
        progress(0.95, desc="Combining")
        combined = " ".join(notes)
        overview = summ(" ".join(combined.split()[:SUM_CHUNK_WORDS_LOCAL]), 130, 40)
    else:
        overview = notes[0]
    body = "## Overview\n" + overview
    if len(parts) > 1:
        body += "\n\n## Section by section\n" + "\n".join(f"- {n}" for n in notes)
    return body + fallback + f"\n\n---\n*{doc['words']:,} words → summary in {time.time() - t0:.1f}s · {engine_label()}*"


def msg_text(m) -> str:
    """Plain text of a chat message. Gradio 6 stores content as a list of blocks."""
    c = m.get("content", "")
    if isinstance(c, str):
        text = c
    elif isinstance(c, dict):
        text = c.get("text", "")
    else:
        text = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
    return re.sub(r"\n\n\*\d+(\.\d+)?s\*$", "", text).strip()  # drop the latency footer


def history_for_llm(history, n: int) -> list[dict]:
    return [{"role": m["role"], "content": msg_text(m)} for m in history[-n:]
            if m.get("role") in ("user", "assistant") and msg_text(m)]


def retrieve(doc, question: str, k: int = TOP_K):
    q = embedder()([question])[0]
    scores = doc["vecs"] @ q
    idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in idx]


def answer(question: str, history, doc):
    question = (question or "").strip()
    if not question:
        return "", history
    history = (history or []) + [{"role": "user", "content": question}]
    t0 = time.time()

    if HF_TOKEN:
        try:
            if doc:
                hits = retrieve(doc, question)
                context = "\n\n".join(f"[Section {i + 1}]\n{doc['chunks'][i]}" for i, _ in hits)
                msgs = [
                    {"role": "system", "content": "You answer questions about a financial report using ONLY the sections given. "
                                                  "Quote figures exactly, with units. Cite sections like (Section 3). "
                                                  "If the sections do not contain the answer, say so plainly. Keep answers under 120 words."},
                ]
                msgs += history_for_llm(history[:-1], 4)  # short memory for follow-ups
                msgs.append({"role": "user", "content": f"Report sections:\n\n{context}\n\nQuestion: {question}"})
            else:
                msgs = [
                    {"role": "system", "content": "You are a concise finance tutor for students. Explain clearly in under 120 words, "
                                                  "with a small numeric example where useful. Not investment advice."},
                ] + history_for_llm(history, 5)
            reply = llm(msgs, max_tokens=300)
            history.append({"role": "assistant", "content": reply + f"\n\n*{time.time() - t0:.1f}s*"})
            return "", history
        except Exception as e:
            if not doc:
                history.append({"role": "assistant", "content": f"The LLM call failed ({e}). Load a report to use local Q&A."})
                return "", history

    if not doc:
        history.append({"role": "assistant", "content": "Load a report first (or try the sample), then ask me about it."})
        return "", history

    hits = retrieve(doc, question, k=3)
    qa = qa_model()
    best = None
    for i, _ in hits:
        res = qa(question=question, context=doc["chunks"][i])
        if best is None or res["score"] > best[1]["score"]:
            best = (i, res)
    i, res = best
    if res["score"] < 0.05 or not res["answer"].strip():
        reply = "I couldn't find that in the report. Try rephrasing, or ask about a figure or topic it covers."
    else:
        chunk = doc["chunks"][i]
        sentences = re.split(r"(?<=[.!?])\s+", chunk)
        support = next((s for s in sentences if res["answer"] in s), "")
        reply = f"**{res['answer'].strip()}**"
        if support:
            reply += f"\n\n> {support.strip()}"
        reply += f"\n\n(Section {i + 1})"
    history.append({"role": "assistant", "content": reply + f"\n\n*{time.time() - t0:.1f}s*"})
    return "", history


# ---------------------------------------------------------------- interface

INTRO = """# FinBrief
**Turn a long financial report into a one-page brief, then ask it questions.**

Upload an annual report, earnings release or research note (PDF or TXT), or paste the text.
FinBrief summarizes it into key numbers, drivers, risks and outlook, and answers questions using only
what the report says, citing the section it used.

<sub>Public rebuild of the GenAI prototype from my Finlatics internship (Jun–Jul 2025). Built with Hugging Face models.
Not investment advice.</sub>
"""

EXAMPLES = [
    "What was revenue and how much did it grow?",
    "What drove the change in operating margin?",
    "What risks does management highlight?",
    "What is the guidance for next year?",
]

with gr.Blocks(title="FinBrief — financial report summarizer") as demo:
    doc_state = gr.State(None)
    gr.Markdown(INTRO)

    with gr.Row(equal_height=False):
        with gr.Column(scale=2):
            file_in = gr.File(label="Report (PDF or TXT)", file_types=[".pdf", ".txt"], type="filepath")
            text_in = gr.Textbox(label="…or paste text", lines=6, max_lines=12,
                                 placeholder="Paste a report, MD&A section or earnings release")
            with gr.Row():
                load_btn = gr.Button("Load report", variant="primary")
                sample_btn = gr.Button("Try the sample report")
            status = gr.Markdown("No report loaded yet.")
        with gr.Column(scale=3):
            sum_btn = gr.Button("Summarize report", variant="primary")
            summary_out = gr.Markdown("*The brief will appear here.*")

    gr.Markdown("### Ask the report")
    chat = gr.Chatbot(height=380, label="Q&A")
    with gr.Row():
        q_in = gr.Textbox(placeholder="e.g. What was the net profit margin?", show_label=False, scale=5)
        ask_btn = gr.Button("Ask", variant="primary", scale=1)
    gr.Examples(EXAMPLES, inputs=q_in)
    clear_btn = gr.Button("Clear chat", size="sm")

    load_btn.click(load_report, [file_in, text_in], [doc_state, status])
    sample_btn.click(load_sample, None, [doc_state, status, text_in])
    sum_btn.click(summarize, doc_state, summary_out)
    ask_btn.click(answer, [q_in, chat, doc_state], [q_in, chat])
    q_in.submit(answer, [q_in, chat, doc_state], [q_in, chat])
    clear_btn.click(lambda: [], None, chat)

if __name__ == "__main__":
    demo.queue().launch()
