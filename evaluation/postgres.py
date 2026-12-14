"""Manage PostgreSQL fault and backup checks in a disposable Docker container."""

import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic, sleep
from uuid import uuid4

DATABASE = "memory_evaluation"
_IMAGE = "pgvector/pgvector:0.8.6-pg18-trixie"


def _docker(*args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        ["docker", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    ).stdout.strip()


@dataclass(frozen=True)
class Postgres:
    """Keep destructive database commands confined to a runner-owned container."""

    name: str
    port: str
    password: str

    def url(self) -> str:
        return f"postgresql+psycopg://postgres:{self.password}@127.0.0.1:{self.port}/{DATABASE}"

    def sql(self, query: str, database: str = DATABASE) -> str:
        """Run a fixture assertion or administrative command inside the container."""
        return _docker(
            "exec",
            self.name,
            "psql",
            "-XAt",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "postgres",
            "-d",
            database,
            "-c",
            query,
        )

    def disconnect(self) -> None:
        """Reject new connections and terminate the service's pooled connections."""
        self.sql(f"ALTER DATABASE {DATABASE} WITH ALLOW_CONNECTIONS false", "postgres")
        self.sql(
            f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '{DATABASE}'",
            "postgres",
        )

    def reconnect(self) -> None:
        self.sql(f"ALTER DATABASE {DATABASE} WITH ALLOW_CONNECTIONS true", "postgres")

    def archive(self, stage: str) -> None:
        """Capture a logical backup in the disposable container."""
        _docker(
            "exec",
            self.name,
            "pg_dump",
            "-U",
            "postgres",
            "-Fc",
            "-f",
            f"/tmp/{stage}.dump",
            DATABASE,
        )

    def restore(self, stage: str) -> str:
        """Restore the archive into a fresh database and return its name."""
        target = f"restore_{stage}"
        _docker("exec", self.name, "createdb", "-U", "postgres", target)
        _docker(
            "exec",
            self.name,
            "pg_restore",
            "-U",
            "postgres",
            "--exit-on-error",
            "-d",
            target,
            f"/tmp/{stage}.dump",
        )
        return target


@contextmanager
def disposable_postgres() -> Iterator[Postgres]:
    """Migrate a fresh database and tear it down even if the evaluation fails."""
    name = f"memory-evaluation-{uuid4().hex}"
    password = uuid4().hex
    try:
        _docker(
            "run",
            "--detach",
            "--rm",
            "--name",
            name,
            "-e",
            "POSTGRES_PASSWORD",
            "-e",
            f"POSTGRES_DB={DATABASE}",
            "-p",
            "127.0.0.1::5432",
            _IMAGE,
            env=os.environ | {"POSTGRES_PASSWORD": password},
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Could not start disposable PostgreSQL. {exc.stderr.strip()}"
        ) from None
    try:
        port = _docker("port", name, "5432/tcp").rsplit(":", 1)[1]
        database = Postgres(name, port, password)
        deadline = monotonic() + 40
        while monotonic() < deadline:
            try:
                _docker(
                    "exec",
                    name,
                    "pg_isready",
                    "-h",
                    "127.0.0.1",
                    "-U",
                    "postgres",
                    "-d",
                    DATABASE,
                )
                break
            except subprocess.CalledProcessError:
                sleep(0.25)
        else:
            raise RuntimeError("Disposable PostgreSQL did not become ready")
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            env=os.environ | {"MEMORY_LAYER_DATABASE_URL": database.url()},
            check=True,
            stdout=sys.stderr,
            timeout=60,
        )
        yield database
    finally:
        _docker("rm", "--force", name)
