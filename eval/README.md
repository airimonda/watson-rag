# Document-QA evaluation set (fake demo day)

A fictional company ("Sampaguita Tidewater Logistics Inc.", Iloilo City) with ~25 mixed-format
documents and 60 spoken-style questions with gold answers. Everything is invented.

## Regenerate

```
uv venv <venv> && uv pip install -p <venv>/bin/python -r eval/requirements.txt
<venv>/bin/python eval/make_corpus.py      # writes eval/corpus/ and eval/demo_fake.zip
<venv>/bin/python eval/check_questions.py  # validates questions.jsonl, exit code 0 = OK
```

`corpus/` and `demo_fake.zip` are git-ignored: the generator is the source of truth. Content is
deterministic (fixed seeds, fixed dates); the zip is not guaranteed byte-identical between runs
because office/PDF libraries embed internal ids.

## Files

- `facts.py` - the shared facts and seeded tables (roster, sales, suppliers, survey, fleet) plus
  `gold()`, the computed answers used by the validator.
- `make_corpus.py` - builds the documents: PDFs (text + table, chart-only numbers, scanned with no
  text layer, budget), DOCX (table + inline diagram, draft budget, letter), PPTX (native chart, table,
  picture), XLSX (Sales + Roster sheets; training schedule), CSV (suppliers 48 rows, survey 120 rows),
  MD, TXT, HTML, JSON, PNG/JPG (charts, org chart, process flow, shipping label, receipt), and a
  nested zip (`archive_2024.zip` with 2 files).
- `questions.jsonl` - 60 questions. Fields: `id, question, answer, accept, sources[{file, where}],
  type, notes`. Extra optional fields: `gold_key` (key into `facts.gold()`), `doc_fact` (web
  questions: the string that must appear in the cited document), `absent_terms` (not_in_docs).
  `accept` strings are digits/short words that a correct answer must contain (all of them, case
  and thousands separators ignored).
- `check_questions.py` - validator (counts, source files exist incl. nested zip, accept strings
  found in extracted text or equal to generator gold, image-only answers do not leak into a text
  layer, not_in_docs terms are absent from the whole corpus).

## Question types (count)

- `single_doc` (12): one fact from one text-bearing document.
- `cross_doc` (10): combine two or more documents (often a small computation).
- `table` (8): compute over csv/xlsx (sum, max, filter, count).
- `chart` (8): answer readable only from a chart image or a native pptx chart.
- `diagram` (4): org chart, process flow, or inline docx diagram.
- `scanned` (4): rasterised PDF with no text layer (needs vision/OCR).
- `image` (4): label or receipt image.
- `web` (5): one document fact plus a stable public fact (URL in `notes`).
- `not_in_docs` (5): answer is in no document; gold is "not in the documents".

Distractors: `budget_2026_draft.docx` vs `budget_2026_final.pdf` have similar but different numbers.

## Skipped

Nothing skipped. Note PDFs are made with reportlab (text/table) and PyMuPDF (scanned).
