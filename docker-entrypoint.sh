#!/bin/sh
set -eu

if [ -n "${YTDLP_COOKIE_SOURCE:-}" ]; then
    if [ ! -r "$YTDLP_COOKIE_SOURCE" ]; then
        echo "YTDLP_COOKIE_SOURCE is not readable: $YTDLP_COOKIE_SOURCE" >&2
        exit 1
    fi

    : "${YTDLP_COOKIE_FILE:=/app/data/youtube-cookies.txt}"
    cookie_dir=$(dirname "$YTDLP_COOKIE_FILE")
    mkdir -p "$cookie_dir"
    temporary_cookie=$(mktemp "$cookie_dir/.youtube-cookies.XXXXXX")
    trap 'rm -f "$temporary_cookie"' EXIT
    cp "$YTDLP_COOKIE_SOURCE" "$temporary_cookie"
    chmod 600 "$temporary_cookie"
    mv "$temporary_cookie" "$YTDLP_COOKIE_FILE"
    trap - EXIT
    export YTDLP_COOKIE_FILE
fi

exec "$@"
