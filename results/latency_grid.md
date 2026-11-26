# Latency grid (2026-11-26)

Time to the first spoken SAY sentence, Mac, OpenRouter. Held-out = 60 natural questions over 20 arXiv papers,
judged by bench/judge.py. Scale = 60 questions (`--per-type 5`) on the 480-file scale corpus with vision captions,
strict scorer. Runs were sequential, nothing else running. Settings are env vars: WATSON_MAX_ROUNDS,
WATSON_PREFETCH_K, WATSON_PROVIDER_SORT, WATSON_REASONING_EFFORT, WATSON_LLM_MODEL.

| run | setting | held judged /60 | held first SAY median / p90 (s) | rounds 1/2/3/4 | cost held | scale strict /60 | scale first SAY median / p90 (s) | fallback-model calls (held) |
|---|---|---|---|---|---|---|---|---|
| A | baseline (defaults: 4 rounds, K=8, minimax, no reasoning setting) | 50 | 8.0 / 19.0 | 25/6/7/22 | $0.12 | 51 | 9.6 / 22.1 | 1 |
| A2 | A again (noise) | 46 | 6.0 / 18.9 | 26/11/4/19 | $0.09 | 50 | 7.3 / 23.2 | 2 |
| B | MAX_ROUNDS=2 | 45 | 5.7 / 17.3 | 26/34/0/0 | $0.06 | - | - | 5 |
| C | MAX_ROUNDS=2 PREFETCH_K=12 | 42 | 5.5 / 25.4 | 28/32/0/0 | $0.07 | - | - | 5 |
| F1 | reasoning effort low, 4 rounds | 47 | 4.6 / 10.9 | 29/13/8/10 | $0.07 | 46 | 5.6 / 15.9 | 0 |
| F2 | effort low, 2 rounds | 47 | 3.7 / 7.2 | 30/30/0/0 | $0.05 | 44 | 3.7 / 7.6 | 0 |
| F3 | effort low, 3 rounds | 49 | 5.3 / 10.5 | 29/8/23/0 | $0.07 | 44 | 3.8 / 10.4 | 1 |
| G | effort low, 2 rounds, K=12 | 43 | 3.3 / 7.2 | 32/28/0/0 | $0.06 | - | - | 0 |
| D | effort low, 2 rounds, PROVIDER_SORT=latency | 47 | 3.1 / 6.3 | 34/26/0/0 | $0.07 | - | - | 0 |
| M2 | effort medium, 2 rounds | 45 | 4.2 / 8.3 | 30/30/0/0 | $0.07 | 44 | 4.5 / 9.5 | 1 |
| M4 | effort medium, 4 rounds  (CHOSEN) | 50 | 3.8 / 12.0 | 29/13/6/12 | $0.07 | 50 | 4.0 / 14.2 | 0 |
| M5 | effort medium, 4 rounds, PROVIDER_SORT=latency | 52 | 4.7 / 10.8 | 26/15/5/14 | $0.08 | 48 | 6.8 / 16.6 | 0 |
| E1 | effort low, 2 rounds, gemini-3.5-flash-lite | 40 | 4.5 / 5.7 | 17/43/0/0 | $0.19 | - | - | 0 |
| E2 | effort low, 2 rounds, gemini-3.1-flash-lite | 37 | 3.0 / 5.3 | 57/3/0/0 | $0.10 | - | - | 0 |
| E3 | effort low, 2 rounds, claude-haiku-5.5 | 44 | 4.9 / 8.6 | 42/18/0/0 | $0.08 | - | - | 0 |
| E4 | effort low, 2 rounds, gpt-4.1-nano | 30 | 4.4 / 7.5 | 37/23/0/0 | $0.06 | - | - | 0 |
| E5 | effort low, 2 rounds, llama-4-scout | 27 | 2.7 / 4.2 | 60/0/0/0 | $0.06 | - | - | 0 |

Notes
- Noise: the same baseline twice (A, A2) gave 50 vs 46 judged (held-out) and 51 vs 50 (scale); first SAY median
  8.0 vs 6.0 s on held-out, 9.6 vs 7.3 s on scale. Differences under ~2 questions or ~1.5 s are noise.
- Root cause of the slow 3-4 round answers: minimax-m3.1-flash refuses "reasoning off" (HTTP 400 "reasoning is
  mandatory"). The client then dropped the field and the model reasoned without a limit; on the forced final answer
  (tools off) it often used all 1200 max_tokens on thinking and returned an empty reply. Each empty reply was
  retried 3 times (~8 s each) before the fallback model answered (~20-30 s total). Sending reasoning.effort fixes it.
- MAX_ROUNDS=2 loses 6-7 questions on the scale set (sql retries and second searches), so it is not chosen.
  Effort "low" loses 4-6 on the scale set (the model gives up with "not in the documents"); "medium" does not.
- PREFETCH_K=12 was worse on accuracy twice (42, 43) and no faster. PROVIDER_SORT=latency: no clear gain
  (M5 vs M4 first-token 2.19 vs 2.25 s for 1-round answers; medians 4.7 vs 3.8 s).
- Other models, none better than minimax: fewer tool calls and faster but less accurate, or slower. Every
  requested model answered; no model errored out. The scale check was skipped for them (no winner).
- A 1-round answer (M4, 29 questions): model call 2.55 s median, of which first token 2.25 s (88 %) and
  generation 0.3 s (12 %). Retrieval 12 ms (up to 175 ms with image picking).
