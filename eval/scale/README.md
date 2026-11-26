# Scale corpus (~1 GB, 12 file types x 40 files)

A larger, per-type test set for the document question-answering assistant.  It answers:
which file type is the weak one (ingest speed, retrieval, answer accuracy)?

- 480 files, exactly 40 per type: pdf (born digital: text, table, figure), pdf_scanned (no text
  layer, slightly rotated, noisy), docx, pptx (native chart), xlsx, csv, md, txt, html, json,
  png (chart / org diagram / timeline), jpg (photo of a sign, receipt or label).
- Each file is about ONE invented site ("Kelvora Quay", ...) of a fictional company.  All files carry
  the same six kinds of fields (budget, headcount, opening date, manager, capacity, on-time rate)
  with different values, so search must find the right *site*.  File names are opaque
  (`pdf_007.pdf`), so a name never gives the answer away.
- One gold question per file (`questions.jsonl`, same schema as `eval/questions.jsonl`, plus
  `entity` and `field`).  The answer exists only in the place that tests the type: table cell
  (xlsx, csv, html, docx), native chart (pptx), figure (pdf), the picture (png, jpg), the scanned
  page (pdf_scanned), a nested field (json), a mid-document section (md, txt).
- Size about 0.95 GB: pdf, docx, pptx, html embed 1-3 unique procedurally drawn JPEG photos
  (about 2 MB each); csv/xlsx have 14k-42k filler rows around the fact row; md/txt/json are several pages.

## Run

```
# generator env: python-docx, python-pptx, openpyxl, matplotlib, pillow, pymupdf, xlsxwriter
python eval/scale/make_scale_corpus.py --out /path/to/scale_corpus    # also writes ../scale_corpus.zip, ~70 s on 10 cores
python eval/scale/check_scale.py --corpus /path/to/scale_corpus        # exit 0 = OK
```

Then ingest the folder (or the zip) and report per type:

```
python -m docqa.ingest scale_corpus.zip --db data/docs.sqlite > ingest.jsonl
python -m docqa.run_eval --db data/docs.sqlite --questions eval/scale/questions.jsonl --per-type 10 --out results/scale.json
python -m docqa.type_report --db data/docs.sqlite --ingest-log ingest.jsonl \
    --questions eval/scale/questions.jsonl --answers results/scale.json
```

Generated files are never committed.  Notes: pdf/xlsx files embed internal ids and timestamps, so
they are not byte-identical between runs (everything else is).  Born-digital PDF text keeps ligature
characters ("fi", "ff"), as real PDFs do; invented site names avoid "fi/fl/ff" so names stay searchable.

## Files

- `entities.py` - the 480 sites, the fields, wording, and `plan()` (single source of truth).
- `textgen.py` - template-based filler prose that never contains a file's gold string.
- `images.py` - filler photos, scanned pages, charts, diagrams, info photos.
- `builders.py` - one builder per file type.
- `make_scale_corpus.py`, `check_scale.py`, `questions.jsonl`.
