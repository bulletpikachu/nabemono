from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Track:
    url: str
    title: str | None = None
    duration: float | None = None


@dataclass
class EnqueueResult:
    started: bool
    count: int
    position: int


@dataclass
class YoutubeSelection:
    tracks: list[Track]
    playlist_title: str | None = None
    truncated: bool = False


def format_duration(seconds: float | int | None) -> str | None:
    if seconds is None:
        return None

    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_track_label(track: Track, elapsed: float | None = None) -> str:
    name = track.title or track.url
    total = format_duration(track.duration)
    if elapsed is not None:
        current = format_duration(elapsed) or "0:00"
        timing = f"{current}/{total}" if total else current
        return f"{name} ({timing})"
    if total:
        return f"{name} ({total})"
    return name
