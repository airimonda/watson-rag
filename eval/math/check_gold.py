"""Ask a vision model whether each gold answer in questions.jsonl is right according to its page.

  python eval/math/check_gold.py --pdfs <folder of PDFs> [--questions eval/math/questions.jsonl]

One small call per question (google/gemini-3.5-flash-lite sees the page image, the question and the gold answer
and replies CORRECT or WRONG with a reason). A second opinion next to reading the pages yourself.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from docqa import ingest, openrouter  # noqa: E402

PROMPT = """Look at this page of a paper. Question: {q}
Proposed answer (LaTeX): {a}
Is the proposed answer exactly correct according to the page, and is the question answerable from this page?
Reply with one word first, CORRECT or WRONG, then one short reason."""


def main():
    import pymupdf

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", required=True)
    ap.add_argument("--questions", default=str(Path(__file__).with_name("questions.jsonl")))
    ap.add_argument("--model", default="google/gemini-3.5-flash-lite")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    cost = wrong = 0.0
    for r in rows:
        src = r["sources"][0]
        page = pymupdf.open(Path(a.pdfs) / src["file"])[int(src["where"][2:]) - 1]
        png = page.get_pixmap(dpi=ingest.PDF_DPI).tobytes("png")
        body = {"model": a.model, "temperature": 0, "max_tokens": 200, "usage": {"include": True},
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": PROMPT.format(q=r["question"], a=r["answer"])},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]}]}
        resp = httpx.post(openrouter.URL, json=body, headers={"Authorization": "Bearer " + openrouter.api_key()}, timeout=120)
        if resp.status_code != 200:
            print(r["id"], "HTTP", resp.status_code)
            continue
        d = resp.json()
        text = (d["choices"][0]["message"].get("content") or "").strip()
        cost += float((d.get("usage") or {}).get("cost") or 0)
        wrong += not text.upper().startswith("CORRECT")
        print(r["id"], text[:140].replace("\n", " "))
    print("not CORRECT: %d of %d, cost $%.4f" % (wrong, len(rows), cost))


if __name__ == "__main__":
    main()
