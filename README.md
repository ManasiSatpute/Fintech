# WhatsApp Bond-Trade Extractor

A FastAPI application that extracts reviewable bond trades from WhatsApp exports.
Parsing, deal-stack context building, LLM extraction, and evidence validation
prepare deals for human review; none of those steps writes chat or deal data to
the database. Only `POST /store/{upload_id}` persists deals marked reviewed,
along with the messages those deals reference.

## Flow

1. `POST /upload` decodes WhatsApp text/JSON exports (UTF-8 and UTF-16), parses
   messages with the main parser, and holds them in an in-memory upload session.
2. `POST /extract/{upload_id}` creates one context per deal stack, calls the
   configured LLM, validates every extracted value against cited source lines,
   and keeps results and review state in memory.
3. A reviewer edits, accepts, or rejects each deal in the UI. Deal statuses are
   exactly `CONCLUDED`, `REJECTED`, and `PENDING`; conclusion/rejection requires
   explicit evidence from the stack.
4. `POST /store/{upload_id}` writes only reviewed deals and their referenced
   messages. The response includes stored/skipped counts. Upload sessions expire
   after `UPLOAD_SESSION_TTL_SECONDS` (default: 3600); upload the export again if
   the session expires or the server restarts.

Deals are grouped by bond identity and participants, not fixed time windows.
Replies can add terms to an existing stack, and sealed stacks are read-only.
Messages with trade signals that cannot be assigned remain visible as unassigned
messages.

## Install and run

Use Windows PowerShell from the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
Copy-Item .env.example .env
python -m uvicorn bond_trade_extractor.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The API docs are at `/docs`; `/llm/health` reports
LLM provider status and `/health/db` reports database backend/schema health
without exposing credentials.

## LLM configuration and data safety

Configure settings in environment variables or a gitignored `.env` file:

- `LLM_PROVIDER`: `ollama`, `groq`, `gemini`, or `openai_compatible`.
- `MODEL_NAME`: model identifier for the selected provider.
- `LLM_MAX_TPM`: token-per-minute budget (`0` disables the application limit).
- `LLM_MAX_OUTPUT_TOKENS`: maximum model output token count.
- `LLM_REASONING_EFFORT`, `LLM_CONCURRENCY`, and `LLM_TIMEOUT_SECONDS` control
  reasoning level, concurrent calls, and request timeout.
- `ALLOW_HOSTED_LLM=false` blocks remote providers.

Real desk data must use a local model unless the team has explicitly approved
otherwise. Hosted providers are permitted only for anonymized test data.
PII-masking is best-effort and does not guarantee anonymization. Never put API
keys in source, tests, logs, documentation, or exported archives.

The `.env.example` contains placeholders only. Provider credentials belong in
environment variables or `.env`, never in code.

## Database

SQLite is the default (`sqlite:///bond_deals.db`). Set `DATABASE_URL` to select
another backend. The MySQL 8 backend uses SQLAlchemy Core and applies its Alembic
baseline automatically at startup.

To run MySQL locally with Docker Compose:

```powershell
$env:MYSQL_ROOT_PASSWORD = "choose-a-local-root-password"
$env:MYSQL_DATABASE = "bond_deals"
$env:MYSQL_USER = "bond_app"
$env:MYSQL_PASSWORD = "choose-a-local-app-password"
docker compose up -d mysql
$env:DATABASE_URL = "mysql+pymysql://bond_app:choose-a-local-app-password@127.0.0.1:3306/bond_deals"
python -m uvicorn bond_trade_extractor.app:app --host 127.0.0.1 --port 8000
```

For an existing MySQL installation, create the database and application user
with appropriate privileges before starting the app. URL-encode special
characters in credentials. Configure `TEST_MYSQL_URL` to run the storage
contract tests against a MySQL test database as well as SQLite:

```powershell
$env:TEST_MYSQL_URL = "mysql+pymysql://bond_app:password@127.0.0.1:3306/bond_deals_test"
python -m pytest -q
```

## Bond reference data

`BOND_REFERENCE_CSV` selects the corporate bond reference file. An optional
`GOVT_SECURITIES_CSV` can provide government-security rows with `isin`, `coupon`,
and `maturity_date` columns. Government securities such as GS, SDL, and T-bills
can be identified by source-supported instrument, coupon, and maturity year
without inventing an ISIN. When multiple reference candidates match, they are
shown for reviewer selection.

## Tests

```powershell
python -m pytest -q
```

The test configuration clears provider/database overrides, avoids reading
`.env`, and confines SQLite connections to temporary storage.
