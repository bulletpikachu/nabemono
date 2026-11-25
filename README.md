# nabemono

## Run with Docker

Install Docker with the Compose plugin, then create the environment file:

```sh
cp .env.example .env
```

Fill in the tokens, API keys, channel ID, and model names in `.env`, then start
the bot:

```sh
docker compose up -d --build
docker compose logs -f nabemono
```

To deploy a new version:

```sh
git pull
docker compose up -d --build
```

Stop the bot with `docker compose down`. The `nabemono-data` volume retains
affection state, analytics, reminders, encrypted Canvas connections and cached
assignments, persona facts, cached Discord images, and the local Wikipedia ZIM.
The first start downloads
`wikipedia_en_all_mini` (about 12 GB) from Kiwix if it is not already present.
Set `WIKIPEDIA_ZIM_PREFIX` to choose a different dump, such as
`wikipedia_en_all_nopic`.

To also delete all persisted bot data, run:

```sh
docker compose down -v
```

## Canvas assignment summaries

Canvas Calendar Feed URLs are private bearer links. Before using the integration,
set `CANVAS_ENCRYPTION_KEY` in `.env`:

```sh
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Keep that key stable across restarts. Changing or losing it makes saved feed URLs
unreadable; users will need to reconnect.

In Canvas, open Calendar, choose **Calendar Feed**, and copy the generated feed
URL. In Discord:

1. Run `/canvas connect` and paste the feed URL into the private modal. New
   connections use the configured default timezone and one-day summary window.
2. Use `/canvas upcoming` for an on-demand refresh and private summary.
3. Use `/canvas configure` to change timezone or look-ahead days.
4. Use `/canvas status` or `/canvas disconnect` to inspect or remove the
   connection.

Nabemono refreshes the feed immediately before each daily DM at 7:00 AM in the
user's configured timezone. On-demand requests refresh unless the feed was
fetched within the last five minutes. If Canvas is temporarily unavailable, the
daily DM uses the last successful cache and marks it as stale. Feed URLs are
encrypted in SQLite, omitted from responses and logs, and deleted with cached
events on disconnect.

## Autonomous replies

In nabemono's channels (`CHANNEL_ID`, one id or several separated by commas), nabemono can speak without being
@-mentioned. Two Gemini decisions (`GEMINI_DECISION_MODEL`) can follow a message
that doesn't mention it, each with its own confidence. Each is one request to
the Gemini Decisions API (`gemini-decision-1` by default): the check's prompt
file is a yes/no question whose calibrated probability is the confidence, and a
second choice question over the conversation's message ids picks the message
to answer. Both are told to stay quiet by default.

- **Reply check** (`prompts/autonomy_reply_check.txt`): is someone talking
  directly to nabemono (naming it, following up on what it said, or using
  Discord's reply on one of its messages), and does the message warrant a
  reply? It runs only on the `AUTONOMY_REPLY_FOLLOWUP_MESSAGES` messages (10 by
  default) after nabemono sends any message in the channel, on each one right
  away; if a decision or reply is still running, that message is checked as
  soon as it finishes. A yes needs `AUTONOMY_REPLY_MIN_CONFIDENCE`, and the
  reply is handled like a mention: all tools, the usual affection update, and a
  note that the person spoke to nabemono without an @-mention
  (`prompts/autonomy_reply_note.txt`). It ends the window.
- **Join check** (`prompts/autonomy_decision.txt`), after
  `AUTONOMY_QUIET_SECONDS` of quiet (15 by default): should nabemono join a
  conversation it isn't part of, for example an unanswered question to the
  room? A yes needs `AUTONOMY_MIN_CONFIDENCE`. The reply is told it wasn't
  addressed (`prompts/autonomy_note.txt`), can use only `AUTONOMY_ALLOWED_TOOLS`
  (search, Wikipedia, persona facts, channel history and image questions by
  default), and doesn't change anyone's affection score.

Every message restarts the join check's timer; a channel that never goes
quiet is still checked after `AUTONOMY_MAX_WAIT_SECONDS`. Neither check replies if a message arrived while
it was deciding, or if nabemono answered an @-mention in that channel during
the window (a mention reply that starts, runs, or finishes during the window, or
while a decision is being made, skips it). There is no cooldown between
autonomous replies. Bot messages, messages starting with `!`, and messages that
mention nabemono never trigger a decision; mentions are answered as usual.
Replies nabemono decides to make are logged as `[AUTONOMY]` lines. Run
`python main.py --log-autonomy` (or set `AUTONOMY_LOG=1`, for Docker) to also
log every message that restarts the timer and every decision with its
confidence, the threshold, the chosen message and the reason. The owner can run
`/autonomy pause`, `/autonomy resume`, or `/autonomy status`.

In the prompt files, `{transcript}` is replaced with the recent messages and
`{user}` with the author being answered. They are read on each use, so edits
take effect without a restart.

## Persona dashboard on Synology

The bot starts a password-protected persona dashboard on container port 8080.
The dashboard at `/` edits the authoritative facts returned by
`persona_search`; changes take effect without restarting the bot. The public
HTTPS endpoint can stay on a
VPS running Caddy while the bot remains on a Synology NAS.

1. Install Tailscale on the Synology NAS and the VPS, then authenticate both to
   the same tailnet.
2. On the NAS, get its stable Tailscale IPv4 address from the Tailscale package
   or with `tailscale ip -4`.
3. In the bot's `.env`, set:

   ```dotenv
   WEB_PUBLISH_HOST=100.x.y.z
   WEB_PORT=8080
   WEB_BASE_URL=https://nabemono.bulletmaji.me
   PERSONA_DASHBOARD_PASSWORD=use-a-long-random-password
   ```

   `WEB_PUBLISH_HOST` binds Docker's published port only to the NAS's
   Tailscale interface. If the Synology firewall is enabled, allow TCP 8080
   from the tailnet, not from the public internet.
4. Point `nabemono.bulletmaji.me` at the VPS and add this to its
   Caddyfile, replacing the upstream address with the NAS's Tailscale address:

   ```caddy
   nabemono.bulletmaji.me {
       reverse_proxy 100.x.y.z:8080
   }
   ```

5. Reload Caddy and rebuild the bot with `docker compose up -d --build`.

Caddy terminates HTTPS and preserves the original `Host` header by default.
The connection from the VPS to the NAS is encrypted by Tailscale, and no router
port needs to be forwarded to the NAS.

The dashboard fails closed with HTTP 503 when
`PERSONA_DASHBOARD_PASSWORD` is empty. Its login cookie is only marked secure
when `WEB_BASE_URL` uses HTTPS, so production deployments must keep that
value set to the public HTTPS origin.
