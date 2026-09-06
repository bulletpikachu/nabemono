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

### YouTube authentication

To play videos that require YouTube sign-in, mount a Netscape-format
`cookies.txt` deployment secret as a file. The provided Compose configuration
mounts `./secrets/cookies.txt` read-only at `/secrets/cookies.txt`, then copies
it to `/app/data/youtube-cookies.txt` when the container starts. `yt-dlp` uses
the writable copy to refresh its session without modifying the original
secret. Do not commit the cookies file or put its contents directly in an
environment variable.

To deploy a new version:

```sh
git pull
docker compose up -d --build
```

Stop the bot with `docker compose down`. The `nabemono-data` volume retains
long-term memory, affection state, analytics, cached Discord images, and the
local Wikipedia ZIM. The first start downloads
`wikipedia_en_all_mini` (about 12 GB) from Kiwix if it is not already present.
Set `WIKIPEDIA_ZIM_PREFIX` to choose a different dump, such as
`wikipedia_en_all_nopic`.
The `model-cache` volume retains downloaded embedding models.

To also delete all persisted bot data and model downloads, run:

```sh
docker compose down -v
```
