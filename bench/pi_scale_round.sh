#!/bin/bash
# One full measurement round on the Pi, run from ~/docqa-dev:
# re-ingest the 480-file per-type corpus, then per-type ingest report, answer-chunk
# recall (original vs paraphrased) and the per-type answer eval (10 per type).
# Usage: bash pi_scale_round.sh <tag>      (results go to ~/scale/<tag>/)
set -u
tag=${1:-round}
out=~/scale/$tag
py=~/docqa-bench/venv/bin/python
mkdir -p "$out"
rm -rf "$out/db"
echo "ingest start $(date +%T)" > "$out/round.log"
$py -m docqa.ingest ~/scale/scale_corpus.zip --db "$out/db/docs.sqlite" > "$out/ingest.log" 2>&1
echo "ingest done $(date +%T)" >> "$out/round.log"
$py -m docqa.type_report --db "$out/db/docs.sqlite" --ingest-log "$out/ingest.log" --questions scale_questions.jsonl > "$out/type_report.md" 2>&1
$py chunk_recall.py --db "$out/db/docs.sqlite" --questions questions_paraphrased.jsonl > "$out/chunk_recall.md" 2>&1
$py -m docqa.run_eval --db "$out/db/docs.sqlite" --questions scale_questions.jsonl --per-type 10 --out "$out/eval_pertype.json" > "$out/eval.log" 2>&1
echo "ROUND_DONE $(date +%T)" >> "$out/round.log"
