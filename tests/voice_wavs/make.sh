#!/bin/sh
# Rebuilds the three spoken test clips with macOS `say` (16 kHz mono 16-bit); used by bench/voice_wav_test.py.
cd "$(dirname "$0")"
say -v Samantha --data-format=LEI16@16000 -o question.wav "Watson, how heavy is the parcel on the shipping label?"
say -v Samantha --data-format=LEI16@16000 -o followup.wav "And who is it addressed to?"
say -v Samantha --data-format=LEI16@16000 -o stop.wav "Watson, stop."
