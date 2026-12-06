from __future__ import annotations

import asyncio
import ipaddress
import socket
import weakref
from collections.abc import Collection
from urllib.parse import urljoin, urlparse

import aiohttp


REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
DEFAULT_MAX_REDIRECTS = 5

# Shared aiohttp.ClientSession per running event loop so production reuses
# connection pools while IsolatedAsyncioTestCase loops stay isolated.
_loop_sessions: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, aiohttp.ClientSession] = (
    weakref.WeakKeyDictionary()
)


async def get_http_session() -> aiohttp.ClientSession:
    """Return a shared aiohttp.ClientSession bound to the current event loop."""
    loop = asyncio.get_running_loop()
    session = _loop_sessions.get(loop)
    if session is None or session.closed:
        session = aiohttp.ClientSession()
        _loop_sessions[loop] = session
    return session


async def close_http_session() -> None:
    """Close the shared aiohttp.ClientSession for the current event loop, if any."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    session = _loop_sessions.pop(loop, None)
    if session is not None and not session.closed:
        await session.close()


def is_public_ip(address: str) -> bool:
    """Return True only for globally routable unicast IP addresses.

    Blocks loopback, RFC1918 private, link-local, CGNAT/Tailscale (100.64.0.0/10),
    multicast, reserved, unspecified, and IPv4-mapped private IPv6 addresses.
    """
    try:
        value = ipaddress.ip_address(address)
    except ValueError:
        return False
    mapped = getattr(value, "ipv4_mapped", None)
    if mapped is not None:
        value = mapped
    return bool(
        value.is_global
        and not (
            value.is_private
            or value.is_loopback
            or value.is_link_local
            or value.is_multicast
            or value.is_reserved
            or value.is_unspecified
        )
    )


async def validate_public_url(
    url: str,
    *,
    allowed_schemes: Collection[str] = ("http", "https"),
    allow_fragment: bool = True,
) -> str:
    """Validate that url uses an allowed scheme and resolves only to public IPs."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in allowed_schemes or not parsed.hostname:
        schemes_label = " or ".join(allowed_schemes)
        raise ValueError(f"url must be an {schemes_label} address")
    if parsed.username or parsed.password:
        raise ValueError("url must not contain credentials")
    if not allow_fragment and parsed.fragment:
        raise ValueError("url must not contain a fragment")

    hostname = parsed.hostname.rstrip(".").lower()
    if (
        hostname == "localhost"
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise ValueError("url cannot point to a local or private address")

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        raise ValueError("url has an invalid port") from None

    # Literal IP addresses don't need DNS lookup.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if not is_public_ip(hostname):
            raise ValueError("url cannot point to a local or private address")
        return parsed.geturl()

    try:
        records = await asyncio.to_thread(
            socket.getaddrinfo,
            hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror:
        raise ValueError(f"host could not be resolved: {hostname}") from None

    addresses = {record[4][0] for record in records}
    if not addresses or any(not is_public_ip(addr) for addr in addresses):
        raise ValueError("url cannot point to a local or private address")
    return parsed.geturl()


def validate_response_peer(response: aiohttp.ClientResponse) -> None:
    """Verify the actual connected peer IP is public (guards against DNS rebinding)."""
    connection = getattr(response, "connection", None)
    transport = getattr(connection, "transport", None) if connection else None
    peer = transport.get_extra_info("peername") if transport else None
    if peer and not is_public_ip(str(peer[0])):
        raise ValueError("url cannot point to a local or private address")


async def fetch_public_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    max_bytes: int = 1_000_000,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    session: aiohttp.ClientSession | None = None,
) -> tuple[str, int, str, dict[str, str], str | None, bytes]:
    """Perform an SSRF-safe GET following redirects hop by hop.

    Returns (final_url, status, reason, headers_dict, charset, raw_bytes).
    """
    current_url = await validate_public_url(url)
    client = session or await get_http_session()
    req_timeout = aiohttp.ClientTimeout(total=timeout)

    for hop in range(max_redirects + 1):
        async with client.get(
            current_url,
            headers=headers,
            allow_redirects=False,
            timeout=req_timeout,
        ) as response:
            validate_response_peer(response)
            if response.status in REDIRECT_STATUSES:
                if hop == max_redirects:
                    raise ValueError("too many redirects")
                location = response.headers.get("Location")
                if not location:
                    raise ValueError("invalid redirect without Location header")
                current_url = await validate_public_url(urljoin(current_url, location))
                continue

            final_url = str(response.url)
            status = response.status
            reason = (response.reason or "").strip()
            resp_headers = dict(response.headers)
            charset = getattr(response, "charset", None)
            if status >= 400:
                return final_url, status, reason, resp_headers, charset, b""
            raw = await response.content.read(max_bytes)
            return final_url, status, reason, resp_headers, charset, raw

    raise ValueError("too many redirects")
