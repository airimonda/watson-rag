#!/bin/bash
# Make 16 kHz mono test questions with macOS `say` (4 voices) plus refs.txt (file|reference text).
set -euo pipefail
out="$(dirname "$0")/clips"
mkdir -p "$out"
: > "$out/refs.txt"
i=0
while IFS='|' read -r voice text; do
  i=$((i+1))
  say -v "$voice" -o "$out/c$i.wav" --data-format=LEI16@16000 "$text"
  printf 'c%s.wav|%s\n' "$i" "$text" >> "$out/refs.txt"
done <<'EOF'
Samantha|How much did the board approve for the Davao warehouse expansion?
Daniel|What was the total revenue of Visayas and Mindanao in fiscal year twenty twenty five?
Karen|Which supplier has the shortest lead time?
Moira|Summarize the main findings of the annual report.
Samantha|What does the chart on slide seven show about headcount?
Daniel|Is remote work allowed, and how many days per week?
Karen|Compare the Batangas plant with the Cebu office.
Moira|What is the current population of Iceland?
EOF
ls "$out"
