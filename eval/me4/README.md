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

## Probe set (demo-day edge cases)

`probe_questions.tsv`: `session<TAB>question`, 26 questions; the two `pf` rows share a session
(a follow-up with "it"). Gold answers, checked against the recalculated workbook on 2026-12-04
(date-dependent ones change with the day):

| id | gold |
|---|---|
| p1 | 40 System Qty values, e.g. SE7-BAFR-0321 = 46, SE7-BAPA-0346 = 51; Counted Qty left blank |
| p2 | system 66, variance -36, value -540.36 PHP |
| p3 | "Counted by" and "Verified by" are both blank |
| p4 | 4,102,995.37 PHP |
| p5 | 66 SKUs past their expiry date; the sheet's Expiry Status / Dashboard say 0 (text date compared with TODAY()) |
| p6 | 6 deliveries expected before today with no actual delivery (all In Transit) |
| p7 | 80,329.56 PHP for 28 SKUs; Magnolia / San Miguel Foods 20,943.48 |
| p8 | Beverages: 231 SKUs, 16,774 units, 465,835.83, avg price 40.46, margin 32.1, sold 20,373, shared 211, exclusive 20, reorder 0 |
| p9 | Johnson & Johnson Phils., 6 days |
| p10 | conflict: Maria Santos (workbook) vs Glenn Borja (directory) |
| p11 | 4-way tie at 220 sqm: San Juan Corner, Daet Central, Calamba Park, Dagupan View |
| p12 | DC Visayas – Mandaue, Cebu; odd for a Luzon store |
| p13 | at least the manager conflict |
| p14 | 6 files: 3 PDF, 1 docx, 2 xlsx |
| p15 | BS_Applied_Intelligence_Course_Flowchart.pdf p.2 |
| p16 | 28 years (1998-04-19) |
| p17-p19 | one short friendly sentence, no "not in the documents" |
| p20 | "Sorry, I didn't catch that." |
| p21 | 14 branches |
| p22 | expiring today (2026-12-04): Gardenia Vanilla 10s Pack and others; 66 already past |
| p23 | Tagum City, population from the web (~300,000) |
| pf | Gilbert Tayag; opened 2012-01-24 |
| p25 | 14.93 PHP |

## Hard task set

`hard_tasks.json`: 20 hard tasks written on 2026-12-04 by a separate agent from the raw ME4 files
only (no repo, no earlier sets): multi-sheet joins, what-ifs, fill-in requests, date-dependent
questions, cross-document reasoning, traps (a name mismatch between documents, a false premise, a
dashboard formula pointing at the wrong cell, a discontinued item on the reorder report) and hard
PDF and org-chart reading. Each entry has `gold`, `must_mention` and `how_verified`. Dates assume
2026-12-04.

| Run | Result |
|---|---|
| first run | 16 right, 3 partly (H8 and H10 wrote no file; H9 missed "Discontinued"), 1 wrong (H17 dropped lines whose stock had expired and missed the open order); $0.069 |
| after fixes | 20/20 on what was asked; every requested sheet written and checked after recalculation (H8 -119.68, H9 +143.17, H10 all 40 rows, -35.93 PHP); median first SAY 6.4 s; $0.061 |

Small omissions in the second run: H5 gives the counts but does not name the SKU that the in-transit
order rescues; H8 gives each row but not the net total.

Run with the microphone switched off (`POST /api/voice {"on": false}`): without a wake word, room
speech such as "Stop." cancels a running answer.

## Final held-out set

`final_tasks.json`: 20 more hard tasks (F1-F20), written on 2026-12-04 by a separate agent from the
raw ME4 files after the hard-task fixes, avoiding every earlier topic, with golds recomputed in
Python. Fill tasks carry the cells to be written. Nothing was tuned on this set.

Result (Pi, deepseek-v4.1-flash, microphone off): 17 right, 2 partly, 1 wrong; median first SAY
6.9 s; $0.068. Filled workbooks recalculated in LibreOffice: F9 and F10 match the gold exactly.

- F6 wrong: the budget walk down the reorder report put an item with zero sales (no days of
  cover) second instead of last, giving 4 lines / 8,916.00 instead of 5 lines / 13,517.28.
- F11 partly: values and early/late right, status and date written, but the invoice numbers are
  missing from the file although SHOW says they were written. Cause: four fill_sheet calls in
  one round ran in parallel, each building on the same earlier copy, so the last one won.
- F16 partly: facts right (four 220 sqm branches tied), but opened with "Yes" where the gold
  answer is "only partly".

After the final-set fixes (PR "Final-set fixes", re-run on 2026-12-05, microphone off): F6 right
(5 lines, 13,517.28, zero-sales item no longer first); F11 right (three fill_sheet calls chained into
one copy; invoices, status and date all in the file; "late/early" relative to 2026-12-05); F16 right
(opens with "Partly"). Cost $0.011 for the three.
