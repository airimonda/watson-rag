"""Pick the pages the equation questions are about (seeded), and save their images to read.

  python eval/math/pick_pages.py --pdfs <folder of PDFs> --pages-dir <out folder> [--n 21 --seed 7]

Finds math-heavy pages with docqa.ingest.pdf_math_share, shuffles them with the seed and takes pages one
by one (at most 2 per paper). The committed questions.jsonl was written by hand from the first 22 pages
this gives for --seed 7 (21 candidates plus the one the script prints first), keeping the 15 that hold a
clear displayed equation, then each gold answer was checked against the page image by a person and by
check_gold.py (a second model reads the page). The 20 held-out arXiv PDFs are not in git.
"""
import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from docqa import ingest  # noqa: E402


def main():
    import pymupdf

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", required=True)
    ap.add_argument("--pages-dir", required=True)
    ap.add_argument("--n", type=int, default=21)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    flagged = []
    for pdf in sorted(Path(a.pdfs).glob("*.pdf")):
        doc = pymupdf.open(pdf)
        flagged += [(pdf.name, p.number) for p in doc if ingest.pdf_math_share(p)]
        doc.close()
    random.Random(a.seed).shuffle(flagged)
    per, picks = collections.Counter(), []
    for name, num in flagged:
        if per[name] < 2 and len(picks) < a.n:
            per[name] += 1
            picks.append((name, num))
    Path(a.pages_dir).mkdir(parents=True, exist_ok=True)
    print("%d math pages in %d papers" % (len(flagged), len({f for f, _ in flagged})))
    for i, (name, num) in enumerate(picks, 1):
        png = pymupdf.open(Path(a.pdfs) / name)[num].get_pixmap(dpi=ingest.PDF_DPI).tobytes("png")
        out = Path(a.pages_dir) / ("c%02d_%s_p%d.png" % (i, name[:-4], num + 1))
        out.write_bytes(png)
        print(out.name)


if __name__ == "__main__":
    main()
