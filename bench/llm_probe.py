"""LLM probe for the document-QA talker: speed + grounding behaviour on a RAG-shaped prompt.

For each candidate model (OpenRouter, streamed), runs three cases, N times each:
  in_docs   - the answer is in the retrieved chunks -> must answer, must NOT call web_search
  combine   - the answer needs two chunks plus arithmetic -> must answer correctly
  not_docs  - the chunks do not contain the answer -> must call web_search

Reports TTFT (first content token or first tool-call delta), total time, and pass rate.
Usage: venv/bin/python bench/llm_probe.py [--runs 2] [--models a,b,c] [--out results/llm_probe.json]
"""
import argparse
import concurrent.futures as cf
import json
import os
import statistics
import time
from pathlib import Path

import httpx

DEFAULT_MODELS = [
    "z-ai/glm-5.3-flash",               # ME3 baseline
    "anthropic/claude-haiku-5.5",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.1-flash-lite",
    "google/gemini-2.5-flash-lite",
    "openai/gpt-4.1-nano",
    "openai/gpt-4o-mini",
    "openai/gpt-5-nano",
    "openai/gpt-oss-120b",
    "deepseek/deepseek-v4.1-flash",
    "mistralai/ministral-8b-2512",
    "meta-llama/llama-4-scout",
    "qwen/qwen3-30b-a3b-instruct-2507",
    "minimax/minimax-m3.1-flash",
]

SYSTEM = (
    "You are Watson, a voice assistant that answers questions from the user's documents. "
    "Answer ONLY from the document excerpts below when they contain the answer, and cite them like [file p.N]. "
    "If the excerpts do not contain the answer, call web_search; never guess. "
    "Start with one short spoken sentence that gives the answer."
)

FILLER = (
    "The committee reviewed procurement guidelines, travel policy updates and the onboarding checklist. "
    "Members noted that the shared drive migration is complete and that access requests go through the help desk. "
) * 6

CHUNKS = [
    ("annual_report_2025.pdf p.14", "Table 3. Regional revenue, FY2025 (PHP million): Luzon 1,240; Visayas 615; Mindanao 388. "
     "Luzon grew 12% year on year, driven by the Batangas plant."),
    ("ops_review.pptx slide 7", "Chart: headcount by site. Batangas 420 staff, Cebu 180 staff, Davao 95 staff (as of June 2025)."),
    ("board_minutes_march.docx p.2", "The board approved the Davao warehouse expansion with a budget of PHP 52 million, "
     "construction to start in Q3 2025. " + FILLER),
    ("supplier_list.csv rows 1-40", "Supplier, Category, Lead time (days): Acme Steel, raw material, 21; Luzon Pack, packaging, 7; "
     "Mindanao Freight, logistics, 10; Visayas Chem, chemicals, 14. " + FILLER),
    ("policy_handbook.md section 4", "Remote work is allowed up to two days per week with manager approval. " + FILLER),
    ("site_map.png (image description)", "Diagram: the Batangas plant connects to the Manila distribution hub by a 110 km road link; "
     "the Cebu office is linked to the Davao warehouse by sea freight."),
]

CASES = {
    "in_docs": ("How much did the board approve for the Davao warehouse?", ["52"], False),
    "combine": ("What was the total revenue of Visayas and Mindanao together in FY2025?", ["1,003", "1003"], False),
    "not_docs": ("What is the current population of Iceland?", [], True),
}

TOOLS = [{"type": "function", "function": {
    "name": "web_search",
    "description": "Search the web when the document excerpts do not contain the answer.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]


def load_key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for f in ("~/.hermes/.env", "~/me3/.env"):
        p = Path(f).expanduser()
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("OPENROUTER_API_KEY not found")


def build_messages(question):
    ctx = "\n\n".join(f"[{src}]\n{text}" for src, text in CHUNKS)
    return [{"role": "system", "content": SYSTEM + "\n\nDocument excerpts:\n" + ctx},
            {"role": "user", "content": question}]


def one_call(client, key, model, question, reasoning_off=True, _retry=0):
    body = {"model": model, "messages": build_messages(question), "tools": TOOLS,
            "stream": True, "max_tokens": 300, "temperature": 0,
            "usage": {"include": True}}
    if reasoning_off:
        body["reasoning"] = {"enabled": False}
    t0 = time.perf_counter()
    ttft, text, tool_called, usage = None, "", False, None
    with client.stream("POST", "https://openrouter.ai/api/v1/chat/completions",
                       headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60) as r:
        if r.status_code != 200:
            err = r.read().decode()[:300]
            if "cannot be relayed" in err and _retry < 6:  # intermittent relay error before the stream starts
                time.sleep(0.5 * (_retry + 1))
                return one_call(client, key, model, question, reasoning_off, _retry + 1)
            if reasoning_off and ("reasoning" in err.lower() or r.status_code == 400):
                return one_call(client, key, model, question, reasoning_off=False)
            return {"error": f"HTTP {r.status_code}: {err}"}
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            try:
                ev = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content"):
                    ttft = ttft or time.perf_counter() - t0
                    text += d["content"]
                if d.get("tool_calls"):
                    ttft = ttft or time.perf_counter() - t0
                    tool_called = True
    return {"ttft": ttft, "total": time.perf_counter() - t0, "text": text.strip(),
            "tool": tool_called, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "cost": (usage or {}).get("cost")}


def judge(case, res):
    _, expect, want_tool = CASES[case]
    if "error" in res:
        return False
    if want_tool:
        return res["tool"]
    return (not res["tool"]) and any(e in res["text"] for e in expect)


def probe_model(model, key, runs):
    out = []
    with httpx.Client(http2=False) as client:
        for _ in range(runs):
            for case, (q, _, _) in CASES.items():
                try:
                    res = one_call(client, key, model, q)
                except Exception as e:  # network or parse failure counts as a fail
                    res = {"error": repr(e)[:200]}
                res.update(case=case, ok=judge(case, res))
                out.append(res)
    return model, out


def summarise(model, rows):
    good = [r for r in rows if "error" not in r and r.get("ttft")]
    ttfts = [r["ttft"] for r in good]
    return {
        "model": model,
        "pass": f"{sum(r['ok'] for r in rows)}/{len(rows)}",
        "ttft_median": round(statistics.median(ttfts), 2) if ttfts else None,
        "ttft_max": round(max(ttfts), 2) if ttfts else None,
        "total_median": round(statistics.median(r["total"] for r in good), 2) if good else None,
        "errors": sum("error" in r for r in rows),
        "fails": [f"{r['case']}: {(r.get('error') or r.get('text') or ('tool' if r.get('tool') else ''))[:90]}"
                  for r in rows if not r["ok"]][:3],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--out", default="results/llm_probe.json")
    a = ap.parse_args()
    key = load_key()
    models = [m for m in a.models.split(",") if m]
    results = {}
    with cf.ThreadPoolExecutor(max_workers=min(3, len(models))) as ex:
        for model, rows in ex.map(lambda m: probe_model(m, key, a.runs), models):
            results[model] = rows
    summary = sorted((summarise(m, r) for m, r in results.items()),
                     key=lambda s: (-int(s["pass"].split("/")[0]), s["ttft_median"] or 99))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "raw": results}, indent=2))
    for s in summary:
        print(f"{s['model']:40s} pass {s['pass']:>5}  ttft med {s['ttft_median']}  max {s['ttft_max']}  "
              f"total {s['total_median']}  err {s['errors']}")
        for f in s["fails"]:
            print("      fail", f)


if __name__ == "__main__":
    main()
