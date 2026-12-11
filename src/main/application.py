"""HTTP entry point for the memory service."""

from fastapi import FastAPI

from main.config import Settings


def create_app() -> FastAPI:
    """Validate configuration before serving requests and assemble the HTTP app."""
    settings = Settings()
    app = FastAPI(title=settings.app_name)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
