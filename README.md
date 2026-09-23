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
long-term memory, affection state, analytics, music telemetry, cached Discord
images, uploaded music while it is queued, and the local Wikipedia ZIM. Uploaded
music is deleted after playback, removal, or the end of its voice session.
The first start downloads
`wikipedia_en_all_mini` (about 12 GB) from Kiwix if it is not already present.
Set `WIKIPEDIA_ZIM_PREFIX` to choose a different dump, such as
`wikipedia_en_all_nopic`.
The `model-cache` volume retains downloaded embedding models.

To also delete all persisted bot data and model downloads, run:

```sh
docker compose down -v
```

## Music web controller on Synology

The bot starts a music controller on container port 8080. Each time it joins a
voice channel it posts an unguessable controller link, which expires when the
bot leaves. The public HTTPS endpoint can stay on a VPS running Caddy while the
bot remains on a Synology NAS.

1. Install Tailscale on the Synology NAS and the VPS, then authenticate both to
   the same tailnet.
2. On the NAS, get its stable Tailscale IPv4 address from the Tailscale package
   or with `tailscale ip -4`.
3. In the bot's `.env`, set:

   ```dotenv
   MUSIC_WEB_PUBLISH_HOST=100.x.y.z
   MUSIC_WEB_PORT=8080
   MUSIC_WEB_BASE_URL=https://music.example.com
   ```

   `MUSIC_WEB_PUBLISH_HOST` binds Docker's published port only to the NAS's
   Tailscale interface. If the Synology firewall is enabled, allow TCP 8080
   from the tailnet, not from the public internet.
4. Point the music subdomain's DNS record at the VPS and add this to its
   Caddyfile, replacing the upstream address with the NAS's Tailscale address:

   ```caddy
   music.example.com {
       reverse_proxy 100.x.y.z:8080
   }
   ```

5. Reload Caddy and rebuild the bot with `docker compose up -d --build`.

Caddy terminates HTTPS and preserves the original `Host` header by default.
The connection from the VPS to the NAS is encrypted by Tailscale, and no router
port needs to be forwarded to the NAS. The controller supports its live event
stream through Caddy without additional configuration.

### Radio stations

The web controller's Radio tab only lists stations configured in
`src/music/radio.py`. Stream URLs remain server-side and cannot be submitted
through the web interface or API. Add future stations to `RADIO_STATIONS`, then
rebuild the container.
