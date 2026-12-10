"""Pytest configuration, offline network socket guard, and determinism fixtures for Plan 7."""

from __future__ import annotations

import os
import random
import socket
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import urllib3.util.connection as urllib3_conn  # noqa: E402

from airspace_grid.config import ProjectPaths  # noqa: E402

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register optional CLI flags for project-root override and explicit live-network runs."""
    parser.addoption(
        "--project-root",
        action="store",
        default=None,
        help="Path to the Plan 7 project root under test (defaults to plan_7_airspace_grid/).",
    )
    parser.addoption(
        "--allow-network",
        action="store_true",
        default=False,
        help="Permit outbound network socket connections during opt-in live integration checks.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers used by Plan 7 test suites."""
    config.addinivalue_line(
        "markers",
        "live_network: opt out of the offline socket guard for explicit live-network tests.",
    )


@pytest.fixture(scope="session")
def project_root(request: pytest.FixtureRequest) -> Path:
    """Return the resolved Plan 7 workspace root (`plan_7_airspace_grid/`)."""
    cli_opt = request.config.getoption("--project-root")
    if cli_opt:
        return Path(cli_opt).resolve()
    env_opt = os.environ.get("AIRSPACE_GRID_PROJECT_ROOT")
    if env_opt:
        return Path(env_opt).resolve()
    return Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_seeds() -> None:
    """Reset Python, NumPy, and PyTorch RNG seeds and enforce single-thread execution."""
    random.seed(42)
    np.random.seed(42)
    torch.set_num_threads(1)
    torch.manual_seed(42)


@pytest.fixture(autouse=True)
def block_outbound_network(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block all non-loopback outbound `socket.create_connection` and HTTP socket calls."""
    if request.config.getoption("--allow-network") or (
        request.node.get_closest_marker("live_network") is not None
    ):
        return

    real_socket_create_connection = socket.create_connection
    real_urllib3_create_connection = urllib3_conn.create_connection

    def _is_allowed_host(address: Any) -> bool:
        if isinstance(address, tuple) and len(address) >= 1:
            host = str(address[0]).strip().lower()
            return host in _LOOPBACK_HOSTS
        return False

    def _guarded_socket_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        if _is_allowed_host(address):
            return real_socket_create_connection(address, *args, **kwargs)
        raise RuntimeError(
            f"Outbound network connection blocked in offline test suite: address={address!r}"
        )

    def _guarded_urllib3_create_connection(
        address: Any,
        *args: Any,
        **kwargs: Any,
    ) -> socket.socket:
        if _is_allowed_host(address):
            return real_urllib3_create_connection(address, *args, **kwargs)
        raise RuntimeError(
            f"Outbound network connection blocked in offline test suite: address={address!r}"
        )

    monkeypatch.setattr(socket, "create_connection", _guarded_socket_create_connection)
    monkeypatch.setattr(urllib3_conn, "create_connection", _guarded_urllib3_create_connection)


@pytest.fixture()
def block_network(block_outbound_network: None) -> None:
    """Explicit alias fixture confirming the offline outbound network guard is active."""
    return block_outbound_network


@pytest.fixture()
def tmp_project_paths(tmp_path: Path) -> ProjectPaths:
    """Provision an isolated temporary `ProjectPaths` tree with all canonical directories."""
    paths = ProjectPaths.from_root(tmp_path)
    paths.ensure_dirs()
    return paths
