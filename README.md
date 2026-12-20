# Prompt Cache Planner

Prompt caching reuses the already-processed prefix of a prompt instead of
recomputing it on every call. It only pays when a large share of the prompt
is identical across calls, calls arrive inside the cache lifetime, and the
cache read price is far enough below the plain input price to cover any
cache write premium.

This tool does that arithmetic before you restructure anything. You give it
the shape of your prompt, your call volume and your provider's prices. It
gives you cached versus uncached cost, the break-even point, and a
restructure checklist matched to your numbers. A second command reads a
real response usage object and tells you whether a cache hit actually
happened, which is the only proof that counts.

No prices are baked in. Providers change them per model, so every price is
an input, in whatever currency you use, per 1M tokens.

![Prompt Cache Planner widget](widget.png)

## Quick start

Python 3.10 or newer, no dependencies.

```bash
python3 prompt_cache_planner.py plan \
  --system-tokens 4000 \
  --tools-tokens 2000 \
  --user-tokens 500 \
  --calls-per-day 1000 \
  --input-price 3 \
  --cache-read-price 0.3 \
  --cache-write-price 3.75
```

Output for those inputs:

```text
Prompt cache plan
  stable prefix (cacheable): 6,000 tokens
  per-call (volatile):       500 tokens
  calls/day: 1000  assumed hit rate: 90%  writes/day: 1

  uncached cost/day: 19.5000
  cached cost/day:   4.9245
  savings/day:       14.5755 (74.7%)
  savings over 30 days: 437.2650

  break-even: 1 cache-hit call(s) to offset the write premium, about 0.3086 calls/day at this hit rate
  verdict: caching pays at this volume
```

The prices above are round example numbers, not a quote for any model.
Copy the three prices for your model from your provider's pricing page:
plain input, cache read (hit), and cache write if your provider charges
one. Leave `--cache-write-price` out if writes cost the same as plain
input.

### Inputs

| Flag | Meaning |
| --- | --- |
| `--system-tokens` | System instructions, identical every call |
| `--tools-tokens` | Tool definitions, identical and in the same order every call |
| `--history-tokens` | Conversation history resent unchanged each call |
| `--user-tokens` | Per-call content that changes every request |
| `--calls-per-day` | Request volume |
| `--input-price` | Plain input price per 1M tokens |
| `--cache-read-price` | Cache hit price per 1M tokens |
| `--cache-write-price` | Cache write price per 1M tokens (default: input price) |
| `--hit-rate` | Share of calls that read the cache, 0 to 1 (default 0.9) |
| `--writes-per-day` | Calls per day that write or rewrite the cache (default 1) |
| `--days` | Horizon for the savings total (default 30) |
| `--json` | Machine-readable output |

The first three token counts form the stable prefix. That ordering is the
whole game: caching matches an exact prefix, so stable content has to come
first and per-call content last. If your prompt currently puts a timestamp,
a user name or retrieved documents ahead of the instructions, the cacheable
share is whatever sits before the first changing token, not the sum of all
repeated text.

`--writes-per-day` is where TTL enters the model. If calls arrive every few
minutes and the cache lives five minutes, expect roughly one write per
expiry gap. If you call twice a day with a five-minute cache, almost every
call is a write and the planner will show caching losing money when writes
carry a premium.

## Verify a real hit

Feeling faster proves nothing. The usage fields in the response do.

```bash
python3 prompt_cache_planner.py check-usage examples/anthropic-usage.json
python3 prompt_cache_planner.py check-usage examples/openai-usage.json
cat response.json | python3 prompt_cache_planner.py check-usage -
```

It accepts a bare usage object or a full response, in either provider
shape:

- Anthropic: `cache_read_input_tokens` above zero is a hit,
  `cache_creation_input_tokens` is what this call wrote, and `input_tokens`
  is only the uncached remainder after the breakpoint. Total input is the
  sum of the three.
- OpenAI: `cached_tokens` inside `prompt_tokens_details` (Chat Completions)
  or `input_tokens_details` (Responses) is the reused part of
  `prompt_tokens` / `input_tokens`.

If both read and write are zero, nothing was cached. The usual cause is a
prefix below the provider minimum: OpenAI caches prompts of 1024 tokens or
more, and Anthropic's minimum depends on the model. Below the minimum the
request succeeds normally and caches nothing, with no error to warn you.

## Widget

`widget/prompt-cache-planner.html` is the same planner as a single
self-contained HTML file. Open it in a browser or drop it into a page. It
runs entirely client-side.

## How the math works

For a stable prefix of C tokens, volatile part of V tokens, N calls a day,
hit rate h and W writes a day, with prices per 1M tokens:

```text
uncached/day = N * (C + V) * input
cached/day   = W * C * write + h*N * C * read + (N - h*N - W) * C * input
               + N * V * input
```

Break-even hits is the write premium divided by the saving per hit:
`W * C * (write - input) / (C * (input - read))`. When writes carry no
premium, caching pays from the first hit. When the read price is not below
the input price, it never pays.

This is a planning model, not a billing replica. It assumes the prefix you
declare is the prefix that matches, and that your hit rate guess is honest.
Measure the real hit rate from usage fields for a week and rerun it.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Sources

- Anthropic prompt caching docs: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- OpenAI prompt caching cookbook: https://developers.openai.com/cookbook/examples/prompt_caching_201
- vLLM automatic prefix caching design: https://docs.vllm.ai/en/v0.18.1/design/prefix_caching/

## License

MIT
