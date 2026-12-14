# Dynamic deal stacking and extraction

## Current application flow

The application parses uploaded WhatsApp exports using the main parser, including
UTF-8/UTF-16 decoding and supported WhatsApp text/JSON formats. It assigns
messages to deal stacks using bond identity and participant/reply context rather
than a fixed time window. A stack context is sent for extraction independently;
messages that carry trade signals but cannot be assigned are returned as
unassigned messages.

The configured LLM extracts structured fields and message-line citations.
Validation checks those citations against the stack snippet, normalizes supported
values, and prevents unsupported values or statuses from being accepted.
`CONCLUDED`, `REJECTED`, and `PENDING` are the only deal statuses.
`CONCLUDED` and `REJECTED` require matching explicit stack evidence; questions
and requests for confirmation do not count as confirmation.

Upload messages, stacks, extraction results, and review states stay in the
in-memory upload session. Database writes happen only through
`POST /store/{upload_id}` after review. That endpoint stores reviewed deals and
only the messages they reference in one transaction. Repeating the same upload
store is idempotent. Expired sessions return a message asking the user to upload
the file again; the expiry duration is configurable with
`UPLOAD_SESSION_TTL_SECONDS`.

## Identification and review

Corporate identities are resolved against the configured corporate reference
CSV using validated ISINs first and source-supported issuer/term details
secondarily. Maturity input supports full dates, compact `DDMONYYYY`,
month/year, and year-only values. A year-only maturity with multiple reference
matches returns `ambiguous_candidates`.

When a government reference CSV is configured with `GOVT_SECURITIES_CSV`
(`isin`, `coupon`, and `maturity_date` columns), GS/SDL/T-bill identification can
return candidate ISINs by coupon and maturity year. Without an available match,
government terms can still produce `identified_by_terms` with no assigned ISIN.
Reviewers can choose a candidate or enter an optional ISIN; that identity edit
reruns identification and is tracked as a user edit.

## Storage backends

The application uses `storage.py` to select SQLite or MySQL from `DATABASE_URL`.
SQLite (`sqlite:///bond_deals.db`) remains the default. MySQL uses SQLAlchemy
Core, the same logical schema, and an Alembic baseline applied at startup.
`GET /health/db` returns backend health and schema version without exposing
connection details. See the [README](../README.md#database) for Docker Compose,
PowerShell setup, and MySQL test instructions.

## Provider configuration and safety

Provider selection uses `LLM_PROVIDER` (`ollama`, `groq`, `gemini`, or
`openai_compatible`) and `MODEL_NAME`. Operational settings include
`LLM_MAX_TPM`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_REASONING_EFFORT`,
`LLM_CONCURRENCY`, `LLM_TIMEOUT_SECONDS`, and `ALLOW_HOSTED_LLM`.
Credentials must come from environment variables or a gitignored `.env`.

Real desk data must go to a local model unless the team has approved an
exception. Hosted providers are allowed only for anonymized test data.
PII-masking is best-effort; do not treat it as a guarantee that chat data is
anonymous.

## Prototype boundary

`scripts/prototype/whatsapp_pipeline.py` is a prototype and is not imported by
the application. The active application path is under
`src/bond_trade_extractor/`.
