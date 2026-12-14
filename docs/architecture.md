# Architecture & Operations Guide

Reference documentation for agents and developers working on `nabemono`.

## Codebase Map

| Area | Key Files | Purpose |
| :--- | :--- | :--- |
| Entrypoint & Bot | `main.py`, `src/bot.py`, `src/config.py` | Discord client, slash commands, event handlers, env configuration |
| Turn & Response Loop | `src/turns.py`, `src/response.py`, `src/gemini.py` | Per-channel turn serialization, in-flight interruption checks, Gemini `generate_content` tool loop |
| Prompts & Memory | `src/prompts.py`, `src/short_term_memory.py`, `prompts/` | Static system prompt, `<turn_context>` builder, watermarked short-term channel memory |
| Autonomy | `src/autonomy.py`, `prompts/autonomy_*.txt` | Gemini Decisions API reply/join checks and timers |
| Tools | `src/tool_registry.py`, `src/tools/` | Unified tool declarations, validation, committing vs read-only classification |
| Vision & Attachments | `src/vision.py`, `src/attachments.py` | Native image caching/attachment, describe-mode fallback, text/PDF/DOCX extraction |
| Analytics | `src/analytics.py` | JSONL stores for `ResponseAnalytics` (including `cached_tokens`) and `AutonomyDecisionRecord` |
| Integrations | `src/canvas/`, `src/iou/`, `src/persona/`, `src/reminders.py`, `src/message_index.py` | Canvas ICS feeds, IOU ledger/cards, Persona SQLite + web UI, reminders, message search index |

## Autonomous Replies

In configured channels (`CHANNEL_ID`, comma-separated), nabemono can speak without an `@`-mention using the Gemini Decisions API (`GEMINI_DECISION_MODEL`, default `gemini-decision-1`). Each check sends one request: a yes/no calibrated probability (confidence) and a choice over recent message IDs. Both default to staying quiet.

- **Reply check (`prompts/autonomy_reply_check.txt`):** Detects direct follow-ups or replies to nabemono without an `@`-mention. Runs immediately on the next `AUTONOMY_REPLY_FOLLOWUP_MESSAGES` messages (default `10`) after nabemono speaks. Passing `AUTONOMY_REPLY_MIN_CONFIDENCE` (`0.7`) triggers a full-tool reply with `prompts/autonomy_reply_note.txt` and normal affection updates.
- **Join check (`prompts/autonomy_decision.txt`):** Runs after `AUTONOMY_QUIET_SECONDS` of quiet (default `15`, capped by `AUTONOMY_MAX_WAIT_SECONDS` = `120`). Passing `AUTONOMY_MIN_CONFIDENCE` (`0.5`) triggers a reply with `prompts/autonomy_note.txt`, restricted to read-only tools marked `autonomy_allowed=True`, without changing affection scores.

Neither check replies if a new message arrives while deciding or if nabemono handles an `@`-mention in that channel during the window. Bot messages, messages starting with `!`, and `@`-mentions never trigger a decision. Run with `--log-autonomy` or `AUTONOMY_LOG=1` for detailed decision logs. Prompts are read from disk on each use so edits apply without restart.

## Canvas Assignment Summaries

Canvas Calendar Feed URLs are private bearer links encrypted at rest in SQLite via Fernet (`CANVAS_ENCRYPTION_KEY`):

```sh
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Keep `CANVAS_ENCRYPTION_KEY` stable across restarts. Nabemono refreshes each user's feed before their daily 7:00 AM DM (in their configured timezone), caches on-demand `/canvas upcoming` refreshes for 5 minutes (`CANVAS_CACHE_SECONDS = 300`), falls back to stale cache if Canvas is unreachable, and deletes encrypted URLs and cached events on `/canvas disconnect`.

## Persona Web Dashboard

Served on container port `8080` (`src/web.py`, `src/persona/web.py`). Visiting `/` allows live editing of authoritative facts returned by `persona_search`.

```dotenv
WEB_PUBLISH_HOST=127.0.0.1
WEB_PORT=8080
WEB_BASE_URL=https://bot.example.com
PERSONA_DASHBOARD_PASSWORD=use-a-long-random-password
```

- Fails closed with HTTP `503` if `PERSONA_DASHBOARD_PASSWORD` is empty.
- Keep bound to `127.0.0.1` or a private interface (e.g. Tailscale) behind an HTTPS reverse proxy (Caddy/Nginx). Login cookies are marked `Secure` only when `WEB_BASE_URL` uses `https://`.

## Persistence & Tests

In Docker (`compose.yaml`), the `nabemono-data` volume mounts at `/app/data` and holds `affection.csv`, `canvas.sqlite3`, `persona.sqlite3`, `reminders.sqlite3`, `response_analytics.jsonl`, `autonomy_analytics.jsonl`, and `images/`.

Run unit tests locally with:

```sh
.venv/bin/python -m unittest discover -s tests
```
