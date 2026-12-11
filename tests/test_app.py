"""Check the HTTP contract and configuration boundary at app creation."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from main.application import create_app


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    """Keep developer settings and local dotenv files from affecting test results."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MEMORY_LAYER_APP_NAME", raising=False)
    monkeypatch.delenv("MEMORY_LAYER_ENVIRONMENT", raising=False)


def test_health_without_external_configuration():
    with TestClient(create_app()) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_environment_overrides_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        "MEMORY_LAYER_APP_NAME=From dotenv\nMEMORY_LAYER_ENVIRONMENT=test\n"
    )
    monkeypatch.setenv("MEMORY_LAYER_APP_NAME", "From environment")

    assert create_app().title == "From environment"


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("MEMORY_LAYER_APP_NAME", "   ", "app_name"),
        ("MEMORY_LAYER_ENVIRONMENT", "invalid", "environment"),
    ],
)
def test_invalid_settings_prevent_app_creation(monkeypatch, variable, value, field):
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValidationError) as error:
        create_app()

    assert error.value.errors()[0]["loc"] == (field,)
