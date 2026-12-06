# nabemono

A Discord bot with autonomous replies, Canvas assignment summaries, and a web persona dashboard.

## Running with Docker

Install Docker with the Compose plugin, then create your environment file:

```sh
cp .env.example .env
```

Fill in the tokens, API keys, channel IDs, and model names in `.env`, then start
the bot:

```sh
docker compose up -d --build
docker compose logs -f nabemono
```

To deploy updates:

```sh
git pull
docker compose up -d --build
```

Stop the bot with `docker compose down`. The `nabemono-data` volume retains
affection state, analytics, reminders, encrypted Canvas connections and cached
assignments, persona facts, and cached Discord images.

To also delete all persisted bot data:

```sh
docker compose down -v
```

## Canvas assignment summaries

Canvas Calendar Feed URLs are private bearer links. Before using the integration,
set `CANVAS_ENCRYPTION_KEY` in `.env`:

```sh
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Keep this key stable across restarts. Changing or losing it makes saved feed
URLs unreadable and requires users to reconnect.

In Canvas, open **Calendar**, choose **Calendar Feed**, and copy the generated
feed URL. In Discord:

1. Run `/canvas connect` and paste the feed URL into the private modal. New
   connections use the configured default timezone and one-day summary window.
2. Run `/canvas upcoming` for an on-demand refresh and private summary.
3. Run `/canvas configure` to change timezone or look-ahead days.
4. Run `/canvas status` or `/canvas disconnect` to inspect or remove the
   connection.

Nabemono refreshes the feed immediately before each daily DM at 7:00 AM in the
user's configured timezone. On-demand requests refresh unless the feed was
fetched within the last five minutes. If Canvas is temporarily unavailable, the
daily DM uses the last successful cache and marks it as stale. Feed URLs are
encrypted in SQLite, omitted from responses and logs, and deleted along with
cached events on disconnect.

## Autonomous replies

In configured channels (`CHANNEL_ID`, one ID or several separated by commas),
nabemono can speak without being @-mentioned. Two Gemini decisions
(`GEMINI_DECISION_MODEL`, defaulting to `gemini-decision-1`) can follow a
message that doesn't mention it, each with its own confidence threshold. Each
check sends one request to the Gemini Decisions API: a yes/no prompt whose
calibrated probability is the confidence, and a choice question over the
conversation's message IDs to pick which message to answer. Both default to
staying quiet.

- **Reply check** (`prompts/autonomy_reply_check.txt`): detects whether someone
  is talking directly to nabemono (naming it, following up on what it said, or
  replying to one of its messages) and warrants a response. It runs immediately
  on each of the next `AUTONOMY_REPLY_FOLLOWUP_MESSAGES` messages (10 by
  default) after nabemono speaks in the channel; if a decision or reply is still
  running, the message is checked as soon as it finishes. Passing
  `AUTONOMY_REPLY_MIN_CONFIDENCE` triggers a normal mention-style reply (all
  tools, standard affection update, and `prompts/autonomy_reply_note.txt`) and
  ends the follow-up window.
- **Join check** (`prompts/autonomy_decision.txt`): runs after
  `AUTONOMY_QUIET_SECONDS` of quiet (15 by default) to decide whether nabemono
  should join a conversation it isn't part of (e.g., an unanswered question to
  the room). Passing `AUTONOMY_MIN_CONFIDENCE` triggers a reply using
  `prompts/autonomy_note.txt`, restricted to read-only tools marked
  `autonomy_allowed=True` (web search/browsing, Discord search/history/context,
  persona facts, and image inspection), without changing affection scores.

Every new message restarts the join check timer; a channel that never goes quiet
is still checked after `AUTONOMY_MAX_WAIT_SECONDS`. Neither check replies if a
new message arrives while deciding, or if nabemono handles an @-mention in that
channel during the window. There is no cooldown between autonomous replies. Bot
messages, messages starting with `!`, and @-mentions never trigger a decision.

Autonomous replies are logged as `[AUTONOMY]` lines. Run
`python main.py --log-autonomy` (or set `AUTONOMY_LOG=1` in Docker) to also log
timer resets and every decision with its confidence, threshold, chosen message,
and reason. The owner can control autonomy in Discord with `/autonomy pause`,
`/autonomy resume`, and `/autonomy status`.

In prompt files, `{transcript}` is replaced with recent messages and `{user}`
with the author being answered. Prompts are read on each use, so edits take
effect without a restart.

## Persona dashboard

The bot serves a password-protected web dashboard on container port `8080`.
Visiting `/` lets you edit the authoritative facts returned by `persona_search`;
changes take effect without restarting the bot.

Configure it in `.env`:

```dotenv
WEB_PUBLISH_HOST=127.0.0.1
WEB_PORT=8080
WEB_BASE_URL=https://bot.example.com
PERSONA_DASHBOARD_PASSWORD=use-a-long-random-password
```

- `WEB_PUBLISH_HOST` and `WEB_PORT` control where Docker publishes the dashboard
  (defaults to `127.0.0.1:8080`). Keep it bound to localhost or a private
  interface (such as a Tailscale IP) rather than exposing it directly to the
  public internet.
- `PERSONA_DASHBOARD_PASSWORD` is required; the dashboard fails closed with HTTP
  503 when it is empty.
- `WEB_BASE_URL` should be set to the public HTTPS origin in production, as the
  login cookie is only marked `Secure` when `WEB_BASE_URL` uses HTTPS.

To expose the dashboard over HTTPS, place it behind a reverse proxy such as
Caddy or Nginx. For example, with Caddy on the same host:

```caddy
bot.example.com {
    reverse_proxy 127.0.0.1:8080
}
```

If the reverse proxy runs on a separate machine, connect the two hosts over a
private network (e.g., Tailscale or WireGuard), bind `WEB_PUBLISH_HOST` to that
private interface, and point `reverse_proxy` to it.
