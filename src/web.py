from __future__ import annotations

import logging

from aiohttp import web

from src.persona.store import PersonaStore
from src.persona.web import PersonaDashboard

logger = logging.getLogger(__name__)


@web.middleware
async def security_headers(
    request: web.Request,
    handler: web.RequestHandler,
) -> web.StreamResponse:
    try:
        response = await handler(request)
    except web.HTTPException as error:
        _apply_security_headers(error)
        raise
    if not response.prepared:
        _apply_security_headers(response)
    return response


def _apply_security_headers(response: web.StreamResponse) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    )
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"


def create_web_app(
    persona_store: PersonaStore,
    dashboard_password: str = "",
    base_url: str = "",
) -> web.Application:
    app = web.Application(middlewares=[security_headers])
    PersonaDashboard(persona_store, dashboard_password, base_url).register(app)
    return app


class WebServer:
    def __init__(
        self,
        host: str,
        port: int,
        persona_store: PersonaStore,
        dashboard_password: str = "",
        base_url: str = "",
    ) -> None:
        self.app = create_web_app(persona_store, dashboard_password, base_url)
        self.host = host
        self.port = port
        self.runner: web.AppRunner | None = None

    async def start(self) -> None:
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, self.host, self.port)
        await site.start()
        logger.info("Nabemono web app listening on %s:%s", self.host, self.port)

    async def close(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None
