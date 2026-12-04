# The demo screen

There is one page, `docqa/ui/display.html`. Through the tunnel open `http://localhost:8301/` on the
laptop and go full screen (Cmd+Ctrl+F on a Mac; `/display` opens the same page, for old
bookmarks). It follows every turn, typed or spoken, from `/api/events`, and shows four screens:

| Screen | When | Shows |
|---|---|---|
| Reading documents | while a zip loads | files done, chunks, pictures described, cost |
| Listening | idle | voice state, three example questions built from the collection's own titles, counts |
| Looking it up | while answering | the question, "Let me check.", live tool steps |
| Answer | after | SAY in big type, SHOW with KaTeX formulas, sources (snippet, picture or SQL), steps, timings, download links from fill_sheet |

## Using it

- **Upload documents.** Drop a `.zip` anywhere on the window, or use the collection chip in the
  header, then "Upload documents...". One zip is read at a time. As soon as the text is
  searchable, the page selects the new collection, so you can ask while pictures are still being
  described.
- **Switch collection or microphone.** Click the collection chip (header, left). The menu lists the
  collections and turns the microphone on or off. Esc closes it.
- **Type a question** (when the microphone fails). Press `/`, or the small "Type a question" button
  in the footer, type, Enter. Esc closes the box.
- **Stop.** Press Esc while Watson works or speaks, or say "stop".
- **Download a filled sheet.** When Watson fills in a workbook, SHOW has a link to the copy.

The audience view stays clean: only the chip's small arrow and the footer button are always
visible. The page needs no internet (Inter and JetBrains Mono in `docqa/ui/fonts/`, KaTeX in
`docqa/ui/katex/`), reconnects by itself after a server restart and scales between 1280x720 and
1920x1080. A screen that connects mid-answer replays the current turn (`/api/events?replay=1`).

## Checking every screen without the model

```bash
python bench/display_replay.py serve          # the real server with scripted answers and a fake ingest
node bench/display_shots.mjs --out DIR        # headless Chrome, one PNG per state
```

The shots include the menu, the drag hint, an upload and a typed question.
