# nabemono

A Discord bot powered by Gemini with autonomous replies, tool use, Canvas assignment summaries, IOU tracking, and a web persona dashboard.

## Quick Start (Docker)

1. Copy the example environment file and fill in your Discord token, Gemini API key(s), channel IDs, and owner ID:

   ```sh
   cp .env.example .env
   ```

2. Build and start the bot:

   ```sh
   docker compose up -d --build
   docker compose logs -f nabemono
   ```

3. Update or stop:

   ```sh
   git pull && docker compose up -d --build
   docker compose down        # keeps data in the nabemono-data volume
   docker compose down -v     # deletes all persisted bot data
   ```

## Features & Commands

- **Chat & Autonomy:** Mention `@nabemono` in any channel, or let it reply/join automatically in configured `CHANNEL_ID` channels. Owner controls: `/autonomy status|pause|resume`, `/clear`.
- **Canvas Summaries:** Set `CANVAS_ENCRYPTION_KEY` in `.env`, then use `/canvas connect`, `/canvas upcoming`, `/canvas configure`, `/canvas status`, and `/canvas disconnect`.
- **Affection & Analytics:** `/affection` (leaderboard), `/setaffection` (owner), `/analytics` (owner).
- **Persona Dashboard:** Password-protected web UI on `WEB_PUBLISH_HOST:WEB_PORT` (default `127.0.0.1:8080`) for editing persona facts live.

## Documentation

Detailed architecture, caching, configuration, and cost documentation lives in [`docs/`](docs/):

- [`docs/architecture.md`](docs/architecture.md) — System overview, autonomy, Canvas, persona dashboard, and codebase map
- [`docs/caching-and-memory.md`](docs/caching-and-memory.md) — Prompt caching, `<turn_context>`, and 100/40 watermark memory compaction
- [`docs/cost-analysis.md`](docs/cost-analysis.md) — Cache hit-rate math and Gemini 4 Hydrogen cost & \$10/mo budget analysis
