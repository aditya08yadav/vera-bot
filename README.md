# Vera message engine (magicpin AI Challenge)

## Approach
- `compose(category, merchant, trigger, customer?)` routes on `trigger.kind` (26 kinds) to a grounded template. Every number, date, offer, source and name comes from the pushed context; nothing is invented.
- Picks the single strongest anchor (digest source, perf delta, expiry days, slot labels, etc.) and ends with one low-effort CTA (usually "Reply YES").
- Category voice and language: dentist peer tone ("Dr. X"), service@price offers, Hindi-English mix when the merchant/customer uses Hindi.
- Customer triggers are sent as `merchant_on_behalf`; customers who opted out of reminders are skipped.
- `/v1/tick` honours suppression keys, sends at most one message per merchant per tick, caps at 20 actions, and returns `[]` when nothing is sendable.
- `/v1/reply` is stateful: auto-reply detection (also across rotating conversation ids), intent hand-off to action, hostile/stop exit, off-topic redirect, and a never-repeat-a-body guard.
- Optional: set `LLM_API_KEY` to have an LLM polish each draft at temperature 0. Output is validated (no invented numbers, no taboo words, length) and falls back to the rule-based draft, so the bot never fails because of the LLM.

## Tradeoffs
Rule-based by default = deterministic, fast (<50 ms), zero cost; LLM polish improves wording but adds latency, so it has a hard time budget per tick.

## Run
    pip install -r requirements.txt
    uvicorn bot:app --host 0.0.0.0 --port 8080 --workers 1
