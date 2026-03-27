# Endo AI v3

## What's new in v3

### 1. COI blocklist
Known dental industry funders (Dentsply Sirona, Kerr, Coltene, Brasseler, Ultradent, 3M, Ivoclar,
VOCO, Septodont, FKG, VDW, Micro-Mega, Mani, Komet, GC America and more) are matched
directly against abstract + title text before Claude is even called.
Claude is only invoked for subtler COI signals (author affiliations, undisclosed grants).
Result: faster and more reliable COI detection, no hallucination risk on obvious cases.

### 2. Currency filter
Papers older than 8 years are tagged `is_old=True` and flagged in results.
Q&A mode receives an injected warning when 6+ of the top 10 papers are old,
instructing Claude to note where evidence may have evolved.
Within the same grade bucket, recent papers sort above older ones.
Word reports now include an "OLD" flag column.

### 3. Claude-based intent classifier
Regex routing replaced with a single Claude call (~$0.001, ~200ms).
Handles nuanced queries like "is apical patency controversial?" correctly.
Results cached in memory for the session — repeated similar queries cost nothing.

### 4. Embed cache
All MedCPT embeddings are cached to `embed_cache.json` on disk.
Cache holds up to 500 entries (LRU eviction at capacity).
Cold-start queries hit HuggingFace; warm queries return instantly.
Cache survives app restarts.

### 5. Feedback loop
Every AI response shows 👍 / 👎 buttons.
Ratings stored in `endo_feedback` Postgres table with:
  - full query text
  - mode (qa / literature_search / deep_learning)
  - answer text
  - list of papers used (pmid, title, year, grade)
  - optional free-text comment
Admin routes: GET /feedback-stats, GET /feedback-gaps
When 500+ positive examples accumulate: export via `feedback.export_fine_tuning_dataset()`

### 6. CME learning record
Every completed job automatically logs to `endo_cme_records` Postgres table.
Credit allocation:
  Q&A / Literature search → 0.25 AMA PRA Category 1 Credit each
  Deep learning 20 min   → 0.33 credits
  Deep learning 60 min   → 1.0 credit
CME credits shown live in sidebar with running total.
Certificate download: GET /download-certificate?user_id=xxx
Certificate is a formatted Word document with full session log.

Disclaimer: Endo AI is not an accredited CME provider. Verify credit acceptance
with your state dental board before submission.

---

## Setup (same as v2)

```
cd C:\Users\boser\endo-ai-v3
copy .env.template .env    ← fill in all 5 keys (same as v2)
py -m pip install -r requirements.txt
py library.py setup
py library.py build        ← skip if copying v2 database (same schema)
py app.py
```

Open: http://127.0.0.1:5000

## New database tables (auto-created on first run)

`endo_feedback`   — feedback records
`endo_cme_records` — CME completion log

Both are created automatically when the app first starts.
No manual migration needed from v2.

## Admin routes

| Route | Purpose |
|-------|---------|
| GET /feedback-stats | Thumbs up/down breakdown by mode |
| GET /feedback-gaps  | Recent downvoted queries (coverage gaps) |
| GET /cme-record?user_id=x | Full CME log for a user |
| GET /download-certificate?user_id=x | Word certificate |

## Pending (v4)

- [ ] Expand library — 80-100 topics vs current 25
- [ ] Multi-user support — accounts, usage tracking, admin dashboard
- [ ] White-label config layer (on hold)
- [ ] Journal prestige tier (on hold)
