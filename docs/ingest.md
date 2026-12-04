# Loading documents (ingest)

`docqa/ingest.py` turns a zip (or a folder) into one collection: `data/<name>/docs.sqlite` plus
`media/` and `originals/`. The server runs it as a subprocess for every upload; it can also be run
by hand:

```bash
python -m docqa.ingest my_docs.zip --db data/mydocs/docs.sqlite          # vision on
python -m docqa.ingest my_docs.zip --db data/mydocs/docs.sqlite --no-vision
```

It prints one JSON progress line per second (`phase`, `files_done`, `chunks`, `images_pending`,
`cost_usd`, ...), and writes the same event to the `progress` table for the screen.

## Run order

1. **Unpack.** The zip is extracted into a temporary folder next to the database. Nested zips are
   opened up to 5 levels deep (`a.zip/b.zip/c.pdf`). Hidden files, Office lock files (`~$...`)
   and `Thumbs.db` are skipped.
2. **Phase A, per file.** The file is parsed inside a savepoint. If it fails, its partial rows are
   rolled back, it is marked `error` with the reason, and the run goes on. Chunks are embedded
   every 256 new chunks.
3. **Phase B.** Every queued picture or page is sent to the vision model, up to 16 at a time with
   retries. Each answer becomes a chunk. Duplicates (same SHA-1) are described once and the text is
   copied.
4. **Done.** The temporary folder is removed. The run returns counts, elapsed time and cost.

## File types

| Type | How it is read |
|---|---|
| `.pdf` | PyMuPDF, page by page (`loc` = `p.N`). Pages with almost no text (scans) or with pictures covering >15% of the page are rendered at 110 dpi for vision. Math-heavy pages and diagram pages go to vision with their own prompts (below). Password-protected PDFs are marked `error`. |
| `.docx`, `.pptx`, `.html` | MarkItDown to markdown (slides keep `slide N`). Equations are converted to LaTeX first (`mathconv.py`). Pictures inside docx/pptx are queued for vision with the slide they sit on. Markdown tables and repeated `Key: value` records become SQL tables. |
| `.xlsx`, `.xlsm` | python-calamine (0.5 s for a 19,000-row workbook on the Pi, against 10 s for openpyxl). Recalculated first if formulas were saved without results. One SQL table per sheet. Pictures inside are queued. The original is kept in `originals/` for fill_sheet. |
| `.csv` | One SQL table. |
| `.doc`, `.ppt`, `.xls`, `.odt`, `.rtf`, `.odp`, `.ods` | Converted with headless LibreOffice to docx / pptx / xlsx, then read as above. Skipped with a reason when LibreOffice is missing. |
| `.md`, `.txt`, `.xml`, `.yaml`, `.log`, `.ini`, `.cfg` | Read as text (UTF-8, else Latin-1). Markdown tables in `.md` become SQL tables. |
| `.json` | One line per list item, so chunks end at item boundaries. |
| Images (`png`, `jpg`, `gif`, `bmp`, `tif`, `webp`) | Queued for vision. Images under 120 px on a side are skipped; images over 2048 px are shrunk. At most 5,000 pictures per collection. |
| Anything else | `skipped` with "unsupported file type". |

## Chunks

Text is split at headings into sections, then packed into chunks of about 1,600 characters
(~400 tokens) without breaking paragraphs. Long tables are split by rows and repeat their header
on every part. Every chunk starts with a line like:

```
7-11_Branch_Directory.docx › 7-Eleven Branch Directory › 007 · 7-Eleven San Juan Corner
```

so a chunk carries its file, the document's title and its heading path into both search and the
model's prompt. Citations use `[file loc]`, for example `[UAI_Org_Chart.pdf p.1]`.

## Tables

Every spreadsheet sheet, CSV, markdown table and set of repeated records becomes a real SQLite
table, so the model can count, sum, filter and rank with SQL.

- **Header row.** The header is the first of the top 10 rows whose text labels fill most of the
  table's width (`pick_header`). Title and note rows above it ("Inventory Workbook",
  "Report date: ...") become searchable text instead of data rows.
- **Columns.** Every column that holds data is kept, also when its header cell is blank (it
  becomes `colN`). Names are lower-case SQL names (`Unit Cost (PHP)` becomes `unit_cost_php`).
  Types are inferred per column (INTEGER, REAL, TEXT); `1,234` reads as a number.
- **Table card.** Each table gets a `schema` chunk: name, source file and sheet, row count, every
  column with its type, notes about formulas, the values of each text column (all of them if
  few, else the commonest) and three sample rows. Search finds the table through the card; the
  model copies exact spellings from it into `WHERE` clauses.
- **Text copy.** The first 1,000 rows are also written out as markdown text, so a row can be
  found by search as well as by SQL. Up to 200,000 rows per sheet go into SQL.

### Formulas

Workbooks written by scripts (openpyxl, pandas, report generators) often store formulas without
their computed results. Read naively, every summary, lookup and status column is empty.

1. `uncalculated_formulas()` counts formula cells with no stored value by scanning the sheet XML.
2. If there are any, headless LibreOffice recalculates the whole workbook into a temporary copy,
   and that copy is read. VLOOKUP, SUMIF, COUNTIF, SUMPRODUCT, IF, DATEVALUE and TODAY all get
   values. The table card notes how many cells were computed and on which date, because `TODAY()`
   takes the load date.
3. Without LibreOffice, a fallback computes only same-row arithmetic (`=K2+L2`, `=M2*I2`,
   `=ROUND(...)`) in SQL and writes the other formulas into the table card so the model can
   apply them itself.

LibreOffice runs with its own profile folder inside the temporary folder, so an open LibreOffice
window or a stale lock file cannot block it. Recalculating the ME4 7-Eleven workbook (15,013
formula cells) takes 8 s on the Pi.

### Tables inside documents

- **Markdown tables** in docx, html and md (as produced by MarkItDown) become tables named
  `t_<file>_table_N`. A table with one data row stays text only. An empty first header row (common
  in Word tables) is skipped.
- **Repeated records.** Documents often hold many blocks of `Key: value` lines with the same
  keys (branch profiles, staff sheets, product specs). When at least 5 blocks share at least 3
  keys, they become a table `t_<file>_records_N`: the block's title line, one column per key, and
  extra columns for `Label value` parts after ` · ` that most records have. For example,
  `Store Profile: Flagship (220 sqm) · Hours 24/7 · Staff 18` gives `store_profile`,
  `store_profile_hours` and `store_profile_staff`. "Which branch opened first" then becomes an
  `ORDER BY`.

## Pictures and vision

`docqa/vision.py` sends a picture to the vision model (`google/gemini-3.5-flash-lite` by default,
`WATSON_VISION_MODEL` to change) with one of three prompts:

| Kind | Used for | Asks for |
|---|---|---|
| `caption` | Images, scans, figure pages, pictures in Office files | A one-line summary, all visible text verbatim, chart data as a markdown table, entities and links for small diagrams |
| `math` | PDF pages where ≥3% of the characters are in a math font or are math symbols, and ≥2 lines are mostly math (at most 30 per file) | Every equation as LaTeX with its number, then what each symbol means |
| `diagram` | PDF pages drawn mostly as lines and boxes: ≥120 line and curve segments, with detected tables covering less than half the page (at most 30 per file) | Every box grouped as drawn, every link as `- A -> B`, legends; "cannot be read reliably" instead of guessing where lines are too dense |

Each result becomes a chunk of that kind, labelled with the page (`file p.N`), and keeps the
picture's path so the screen can show it as a source. While phase B is still running, the
answer loop attaches the pending page pictures of a matching file directly to the question.

## Embeddings

After every 256 new chunks, the chunks are embedded with Model2Vec `potion-base-8M` (a static
model: a token lookup and an average, 256 dimensions) and stored as float16 vectors. The model
name and dimension are written to `meta`; a database embedded with another model falls back to
keyword search instead of mixing vector spaces.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `TARGET` | 1,600 | characters per chunk |
| `MAX_TABLE_ROWS` / `MAX_TEXT_ROWS` | 200,000 / 1,000 | rows loaded into SQL / also written as text |
| `MAX_MATH_PAGES`, `MAX_DIAGRAM_PAGES` | 30, 30 | per PDF |
| `MAX_ZIP_DEPTH` | 5 | nested zips |
| `--max-images`, `--concurrency` | 5,000, 16 | vision limits |
| `WATSON_VISION_MODEL` | `google/gemini-3.5-flash-lite` | vision model |
| `WATSON_EMBED_MODEL` | `models/potion-base-8M` | embedding model |

## Equations

- **PDF.** A page is math-heavy when at least 3% of its characters are set in a math font (CMMI,
  CMSY, CMEX, Latin Modern Math, newtx, STIX, Cambria Math, Symbol, ...) or are math symbols and
  Greek letters, and at least two lines are mostly math (`pdf_math_share`). Those pages go to the
  vision model with the math prompt. The result is a searchable chunk of kind `math` labelled
  `file p.N`, next to the page's normal text. The count and cost are in the progress events
  (`math_pages`, `math_cost_usd`).
- **docx / html.** Equations are lifted out before MarkItDown reads the file and put back as
  `$...$` / `$$...$$` (`docqa/mathconv.py`): Word OMML and html MathML (or KaTeX annotations)
  become LaTeX. md and txt pass through as written.
- **Answers.** SHOW writes formulas as LaTeX and the screen typesets them with KaTeX. SAY speaks
  formulas in words, and `docqa/spoken.py` turns anything that slipped through (LaTeX, Unicode
  symbols, `x^2`, `a = b`) into words just before Piper reads it.
