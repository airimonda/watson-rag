# me4 question sets

Questions for the ME4 demo zip (`me4.zip`: UAI curriculum, course flowchart and org chart PDFs,
7-Eleven branch directory docx, 7-Eleven and Mighty Mart inventory workbooks). The zip itself is not
in the repo.

- `sheet_questions.txt`: the 19 questions used while fixing ingest on 2026-12-04 (tuning set).
  Gold answers: Q14's workbook answer is Maria Santos (Store Info sheet); the branch directory lists
  Glenn Borja for the same branch, so the documents conflict.
- `fresh_questions.json` / `.txt`: 20 questions written afterwards by a separate agent that saw only
  the raw files, never the sheet questions or the fixes (held-out set). Each entry has the gold answer
  and how it was verified.

Results on the Pi (deepseek/deepseek-v4.1-flash, collection me4-20261204-172028, 2026-12-04):
sheet 19/19 (first SAY median 3.1 s, $0.026); fresh 20/20 (first SAY median 4.0 s, $0.020).

Run one set through the live server on the Pi:

```bash
while IFS= read -r q; do
  curl -sN -X POST -H 'Content-Type: application/json' \
    --data-binary "$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[1], "session": "eval"}))' "$q")" \
    http://127.0.0.1:8301/api/ask > /dev/null
done < eval/me4/fresh_questions.txt
# answers: the last turns of data/pilot_log.jsonl with session "eval"
```
