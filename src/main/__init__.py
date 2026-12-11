"""Expose the memory service application for `uvicorn main:app`."""

from main.application import create_app

app = create_app()
