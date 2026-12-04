# WhatsApp Bond Trade Extraction

A local FastAPI application that turns WhatsApp exports into reviewable bond-trade
records. Deterministic parsing, validation, source evidence, and reference matching
surround an LLM that interprets the conversation. The application is assistive: it
does not execute trades, and extracted records require human review.

## Current behavior

- `POST /upload` parses a WhatsApp text or JSON export and retains it in an
  in-memory upload session.
- `POST /extract/{upload_id}` starts extraction in the background and immediately
  returns a `job_id` and `contexts_total`. Poll
  `GET /extract/{upload_id}/progress` for progress and the completed result;
  `POST /extract/{upload_id}/cancel` stops new contexts from being scheduled.
  Contexts run up to `LLM_CONCURRENCY` at a time, and final deal ordering remains
  chronological. The completed result keeps its existing response shape; its
  `llm_usage` summary reports extraction calls, contexts skipped without a trade
  signal, and aggregate prompt/completion tokens.
- `GET /llm/health` checks the configured provider and reports its safe health
  status without exposing credentials.
- `PATCH /deals/{upload_id}/{deal_index}` accepts edits to the supported deal
  fields, revalidates and re-identifies that deal, and marks it reviewed.
- `POST /deals/{upload_id}/{deal_index}/review` sets a deal's state to
  `reviewed`, `rejected`, or `not_reviewed`. Deals start as not reviewed.
- Bond identification uses only the source messages cited for the extracted
  identity fields. A primary ISIN must be source-supported, structurally valid,
  and checksum-valid. A contradictory source-supported issuer blocks linking.
  Secondary matching requires an exact normalized issuer and at least one
  corroborating, source-supported reference detail. Ambiguous, invalid, conflicting,
  unsupported, and unmatched cases do not receive an automatic reference-bond link.
- Clean price is retained only when a cited line explicitly labels the value as a
  price. Yield, coupon, and trade amount are not used to calculate or infer price.
- `POST /store/{upload_id}` requires JSON such as
  `{"verified_indices":[0,2]}` and stores only those indices after each has been
  marked reviewed. Missing or empty indices are rejected. Parsed messages are
  still persisted for the whole upload, including messages belonging only to
  unreviewed or rejected deals. Persistence is atomic; a failure rolls back the
  upload. Repeating a stored upload skips its extraction results and reports
  that they were not applied.
- `GET /data` returns persisted transaction, bond, and message records to the UI.
  `GET /samples` lists available sample files, and
  `POST /load-sample/{filename}` loads one by name.

Upload sessions are in memory and expire after the configured TTL; after a server
restart, an upload must be submitted again. The API has no authentication or
authorization. Run it only on a trusted local machine; do not expose it to a
network or treat it as a production service.

## Requirements and installation

The repository's `requirements.txt` is an environment snapshot, not a minimal
application dependency manifest. It includes unrelated packages and a platform-
specific `uvloop` entry; do not install it wholesale for this application.

Python was tested in the project's current Python 3.13 environment. Other Python
versions have not been certified here.

On Windows PowerShell:

```powershell
python -m venv C:\venvs\fintech
C:\venvs\fintech\Scripts\Activate.ps1
python -m pip install fastapi uvicorn python-multipart pydantic ollama langchain-ollama openai python-dotenv pytest httpx
```

Ollama must also be installed and available when `LLM_PROVIDER=ollama` (the
default). Hosted providers are `groq`, `gemini`, and `openai_compatible`; supply
their credentials with environment variables or a local, gitignored `.env` file.
Groq and Gemini can use their provider-specific API-key variables.

For each extraction call, the model receives the selected conversation context
snippet plus the fixed extraction rules, glossary, examples, and (for hosted
providers) JSON schema. The original upload file is not sent as one whole file.
With `PII_MASKING_ENABLED=true` (the default), `privacy.mask_pii` masks detected
phone numbers, emails, URLs, numeric `@mentions`, and bank/account-number
patterns. Sender names are masked only when `MASK_PERSON_NAMES=true`; otherwise
they remain in the snippet. Masking is best-effort, and chat text may still
contain personal or confidential information. Use only synthetic or explicitly
approved data.
For a non-local provider, the page displays the provider host and asks for
confirmation once per browser session by default. `ALLOW_HOSTED_LLM=false`
blocks extraction server-side for remote providers, regardless of UI settings.

To keep processing local, run Ollama locally and select an installed local model:

```powershell
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_HOST = "http://localhost:11434"
$env:MODEL_NAME = "<installed-local-model>"
```

The default model remains `gemma4:31b-cloud`; that model is hosted by Ollama.

## Reference CSV

Set `BOND_REFERENCE_CSV` to the reference file path. Its default is
`ISIN_DETAILS.csv` beside `config.py`. The file is read into an immutable in-memory
index; it is not copied into SQLite. Required headers are:

```text
ISIN,NAME_OF_ISSUER,SECURITY_DESCRIPTION,MATURITY_DATE,INTEREST_RATE,CURRENCY
```

If the reference file is unavailable or invalid, extraction can continue, but
identification is marked unavailable and records must be reviewed. The index is a
process snapshot; restart the application or explicitly reload it after changing
the CSV.

## Configuration

These defaults are defined in `config.py`:

| Environment variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `groq`, `gemini`, or `openai_compatible` |
| `MODEL_NAME` | `gemma4:31b-cloud` | Model identifier used by the selected provider |
| `LLM_API_KEY` | provider-specific fallback | Hosted provider credential; falls back to `GROQ_API_KEY` or `GEMINI_API_KEY` for the matching provider |
| `LLM_BASE_URL` | Groq/Gemini provider URL | OpenAI-compatible API URL; set for `openai_compatible` |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-request timeout |
| `LLM_CONCURRENCY` | `1` | Maximum in-process concurrent calls |
| `LLM_MAX_RATE_LIMIT_RETRIES` | `3` | Maximum retries after HTTP 429 |
| `LLM_MAX_OUTPUT_TOKENS` | `4000` | Hosted-provider output token cap |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort for `openai/gpt-oss` models (`low`, `medium`, `high`) |
| `LLM_MAX_TPM` | `0` | Optional hosted-provider token-per-minute budget; `0` disables the limiter |
| `PROMPT_EXAMPLES_LEAN` | `true` | Omit empty fields from example expected outputs and serialize examples compactly |
| `HOSTED_LLM_REQUIRE_CONFIRM` | `true` | Ask once per browser session before sending chat text to a remote provider |
| `ALLOW_HOSTED_LLM` | `true` | Allow remote provider calls; set `false` to block them at `/extract` |
| `OLLAMA_NUM_CTX` | `8192` | Context window allocated to each Ollama extraction request; larger values use more memory |
| `MAX_CONTEXTS` | `none` | Maximum contexts per extraction; `none` means no cap |
| `OWN_SENDER_NAMES` | empty | Comma-separated names used to identify the owner's side |
| `GAP_MINUTES` | `15` | Time gap used when grouping messages |
| `DAY_FIRST_DEFAULT` | `true` | Date-order fallback for ambiguous dates |
| `LLM_RETRIES` | `1` | Retry count for failed or invalid model output |
| `MARKET_HOLIDAYS` | empty | Comma-separated ISO dates for settlement calculations |
| `PII_MASKING_ENABLED` | `true` | Mask configured contact/account patterns before inference |
| `MASK_PERSON_NAMES` | `false` | Also mask detected person names |
| `RELEVANCE_THRESHOLD` | `3` | Minimum relevance score for a context |
| `REVIEW_CONFIDENCE_THRESHOLD` | `0.7` | Confidence below which a deal needs review |
| `ALLOWED_ORIGINS` | localhost origins | CORS allowlist |
| `MODEL_CONTEXT_LENGTH_FALLBACK` | `262144` | Context length if Ollama metadata is unavailable |
| `BOND_REFERENCE_CSV` | `ISIN_DETAILS.csv` beside `config.py` | Reference CSV path |
| `UPLOAD_SESSION_TTL_SECONDS` | `3600` | In-memory upload-session lifetime |

The SQLite database path is currently the relative path `bond_deals.db` in the
process working directory. It is not configured by an environment variable.
Importing `app.py` initializes the database and applies supported migrations.
**Do not start the app in a directory containing a valuable database unless that
database is intentionally the target.** For a demo, use a disposable project copy
or other isolated working directory and a synthetic reference CSV.

## Start the application

Run from the project directory (or an isolated copy of it), so the relative
`static/` and sample-file paths resolve:

```powershell
# Ollama (default)
$env:LLM_PROVIDER = "ollama"
$env:MODEL_NAME = "gemma4:31b-cloud"
$env:OLLAMA_NUM_CTX = "8192"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

For Groq, set a Groq API key in the shell or in `.env` (do not put a real key
in source control):

```powershell
$env:LLM_PROVIDER = "groq"
$env:GROQ_API_KEY = "your-groq-api-key"
$env:MODEL_NAME = "openai/gpt-oss-120b"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The configured provider can be checked at `http://127.0.0.1:8000/llm/health`.
Set `LLM_PROVIDER=gemini` or `LLM_PROVIDER=openai_compatible` and configure
`MODEL_NAME`, `LLM_API_KEY`, and, for the latter, `LLM_BASE_URL` to use another
compatible endpoint.

To compare extraction results using the legacy and compact example prompts,
run `python scripts\compare_prompts.py testFiles\chat_real_world.json`. The
script makes two provider calls per eligible context.

Open `http://127.0.0.1:8000`. The default host binds locally. Do not use a
public-facing host or disable masking for sensitive data without an approved
deployment and privacy review.

## Database initialization and migrations

The app initializes SQLite on import. New databases receive the current schema;
recognized older schema versions are upgraded by versioned migrations. Foreign
keys are enabled and verified on project connections. The schema has nullable
transaction bond links, a unique partial index for non-null bond ISINs, and
identification audit records.

Migration of a real database is a persistent change. Back up the file first and
do not test migrations against the production or personal database. Migration
failure due to duplicate non-null bond ISINs requires manual review; automated
migration does not delete duplicate bond rows.

Older application versions could leave an upload only partly identified. Current
duplicate-upload handling intentionally skips an upload if its source hash is
already stored; it does not repair historical partial writes. The database has
no manifest of expected upload rows, so missing transactions cannot all be
detected. On a verified backup or an approved read-only connection, this query
counts existing transactions whose identification status is missing or lacks a
matching audit row:

```sql
SELECT source_hash,
       COUNT(*) AS transaction_count,
       SUM(CASE
             WHEN t.identification_status IS NULL
               OR NOT EXISTS (
                 SELECT 1
                 FROM identification_audit a
                 WHERE a.transaction_id = t.transaction_id
                   AND a.identification_status = t.identification_status
               )
             THEN 1 ELSE 0
           END) AS transactions_missing_matching_audit
FROM transactions t
WHERE source_hash IS NOT NULL
GROUP BY source_hash
HAVING transactions_missing_matching_audit > 0;
```

This cannot detect expected transactions that were never inserted. For recovery,
verify a backup, reprocess the original upload in an isolated database, compare
the deterministic transaction IDs and audit evidence, and have a reviewer approve
any manual repair. Never overwrite established links or delete audit rows as an
automatic recovery step.

## Tests and database isolation

Run the suite from the repository root:

```powershell
python -m pytest -q
```

Pytest loads `tests/conftest.py`, redirects SQLite's bound default database paths
before app import, and rejects file-backed SQLite connections outside OS temporary
storage. In-memory connections are allowed. The guard applies to the pytest run;
it does not protect manually launched scripts or the application outside pytest.
Use only the guarded pytest command for automated validation.

## Data handling

- Use synthetic fixtures for development and testing. Never commit private chats,
  generated reports containing excerpts, credentials, or local database files.
- PII masking is a best-effort pattern-based safeguard; it may miss sensitive
  content. The default cloud model sends chat text to hosted inference.
- Inference and reference-loading failures return generic client messages with
  safe error categories and correlation IDs where available. Server logs are
  intended for controlled local diagnostics and should still be access-restricted.
- This project has not had a browser-level demo verified as part of this README
  update.
