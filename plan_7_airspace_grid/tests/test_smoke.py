"""Task 1 smoke tests: toolchain prerequisites, offline socket guard, determinism & config."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import os
import shutil
import socket
from pathlib import Path

import pytest
import requests


@pytest.mark.parametrize("binary", ["pdflatex", "bibtex", "pdfinfo", "pdftotext"])
def test_report_toolchain_binaries_on_path(binary: str) -> None:
    """Verify LaTeX and Poppler report build/audit binaries resolve on PATH."""
    resolved = shutil.which(binary)
    assert resolved is not None, f"Required system binary {binary!r} not found on PATH"


def test_conftest_blocks_outbound_socket_connections() -> None:
    """Verify `conftest.py` blocks outbound `socket.create_connection` and `requests` calls."""
    with pytest.raises(RuntimeError, match="Outbound network connection blocked"):
        socket.create_connection(("example.com", 443), timeout=0.1)

    with pytest.raises(
        (RuntimeError, requests.exceptions.ConnectionError),
        match="Outbound network connection blocked",
    ):
        requests.get("https://example.com", timeout=0.1)


def test_package_import_enforces_single_thread_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing `airspace_grid` must pin BLAS/OpenMP/PyTorch threads to 1 and `MPLBACKEND=Agg`."""
    import torch

    assert torch.get_num_threads() == 1

    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "MPLBACKEND",
    ):
        monkeypatch.delenv(env_var, raising=False)

    torch.set_num_threads(2)
    import airspace_grid

    importlib.reload(airspace_grid)

    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["MPLBACKEND"] == "Agg"
    assert torch.get_num_threads() == 1
    assert airspace_grid.__version__ == "0.1.0"


def test_grid_3d_spec_yields_351_candidate_cells() -> None:
    """Verify `GRID_3D_SPEC` matches exact KBTP 3D route-grid geometry (13 * 9 * 3 == 351)."""
    from airspace_grid.config import GRID_3D_SPEC, Grid3DSpec

    assert GRID_3D_SPEC == Grid3DSpec()
    assert GRID_3D_SPEC.dx_km == 0.8
    assert GRID_3D_SPEC.dy_km == 0.8
    assert GRID_3D_SPEC.x_bounds_km == (-4.8, 5.6)
    assert GRID_3D_SPEC.y_bounds_km == (-3.2, 4.0)
    assert GRID_3D_SPEC.z_bands_m == ((50.0, 350.0), (350.0, 650.0), (650.0, 1200.0))
    assert GRID_3D_SPEC.min_airborne_agl_m == 50.0
    assert GRID_3D_SPEC.min_airborne_speed_ms == 15.0
    assert GRID_3D_SPEC.window_minutes == 15
    assert GRID_3D_SPEC.active_hours == (7, 21)

    assert GRID_3D_SPEC.nx == 13
    assert GRID_3D_SPEC.ny == 9
    assert GRID_3D_SPEC.nz == 3
    assert GRID_3D_SPEC.nx * GRID_3D_SPEC.ny * GRID_3D_SPEC.nz == 351
    assert GRID_3D_SPEC.total_candidate_cells == 351

    with pytest.raises(dataclasses.FrozenInstanceError):
        GRID_3D_SPEC.dx_km = 1.0  # type: ignore[misc]


def test_canonical_spatial_and_split_constants() -> None:
    """Verify KBTP, Hengqin-Macao, FAA hub airports, and chronological split constants."""
    from airspace_grid.config import (
        FAA_HUB_AIRPORTS,
        FAA_SPLIT_QUARTERS,
        HENGQIN_ALT_BANDS_M,
        HENGQIN_H3_RES,
        HENGQIN_MACAO_BBOX,
        HENGQIN_MACAO_CRS,
        KBTP_ORIGIN,
        KBTP_RUNWAY_HEADING_DEG,
        TRAJAIR_SPLIT_COUNTS,
    )

    assert KBTP_ORIGIN == (40.7766, -79.9508, 380.4)
    assert KBTP_RUNWAY_HEADING_DEG == 79.0

    assert HENGQIN_MACAO_BBOX == (113.49, 22.09, 113.60, 22.22)
    assert HENGQIN_MACAO_CRS == "EPSG:32649"
    assert HENGQIN_H3_RES == 8
    assert HENGQIN_ALT_BANDS_M == ((0.0, 60.0), (60.0, 120.0), (120.0, 300.0))

    assert FAA_HUB_AIRPORTS == ("PIT", "AGC", "MIA", "SAN", "JFK", "SFO", "BOS")
    assert TRAJAIR_SPLIT_COUNTS == (77, 17, 17)
    assert sum(TRAJAIR_SPLIT_COUNTS) == 111

    assert FAA_SPLIT_QUARTERS["train_max"] == "FY24_Q4"
    assert FAA_SPLIT_QUARTERS["val_fy"] == "FY25"
    assert FAA_SPLIT_QUARTERS["test_fy"] == "FY26"
    assert FAA_SPLIT_QUARTERS.train_max == "FY24_Q4"
    assert FAA_SPLIT_QUARTERS.val_fy == "FY25"
    assert FAA_SPLIT_QUARTERS.test_fy == "FY26"


def test_project_paths_and_sha256_file(tmp_path: Path, project_root: Path) -> None:
    """Verify `ProjectPaths` layout, `ensure_dirs()`, and streamed `sha256_file()` digest."""
    from airspace_grid.config import ProjectPaths, sha256_file

    default_paths = ProjectPaths.from_root()
    assert default_paths.root == project_root

    paths = ProjectPaths.from_root(tmp_path)
    assert paths.root == tmp_path.resolve()
    assert paths.raw_dir == tmp_path.resolve() / "data" / "raw"
    assert paths.interim_dir == tmp_path.resolve() / "data" / "interim"
    assert paths.frozen_dir == tmp_path.resolve() / "data" / "frozen"
    assert paths.outputs_dir == tmp_path.resolve() / "outputs"
    assert paths.figures_dir == tmp_path.resolve() / "outputs" / "figures"
    assert paths.metrics_dir == tmp_path.resolve() / "outputs" / "metrics"
    assert paths.predictions_dir == tmp_path.resolve() / "outputs" / "predictions"
    assert paths.tables_dir == tmp_path.resolve() / "outputs" / "tables"
    assert paths.report_dir == tmp_path.resolve() / "report"

    paths.ensure_dirs()
    for subdir in (
        paths.raw_dir,
        paths.interim_dir,
        paths.frozen_dir,
        paths.outputs_dir,
        paths.figures_dir,
        paths.metrics_dir,
        paths.predictions_dir,
        paths.tables_dir,
        paths.report_dir,
    ):
        assert subdir.is_dir(), f"Expected directory {subdir} to exist after ensure_dirs()"

    with pytest.raises(dataclasses.FrozenInstanceError):
        paths.root = tmp_path  # type: ignore[misc]

    payload = b"plan7-airspace-grid-determinism-check\n" * 4096
    sample_file = paths.raw_dir / "sample.bin"
    sample_file.write_bytes(payload)
    assert sha256_file(sample_file) == hashlib.sha256(payload).hexdigest()


def test_tmp_project_paths_fixture_and_loopback_allowed(tmp_project_paths: object) -> None:
    """Verify `tmp_project_paths` fixture creates dirs and loopback sockets remain permitted."""
    from airspace_grid.config import ProjectPaths

    assert isinstance(tmp_project_paths, ProjectPaths)
    assert tmp_project_paths.raw_dir.is_dir()
    assert tmp_project_paths.report_dir.is_dir()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as client:
            conn, _ = server.accept()
            with conn:
                client.sendall(b"ok")
                assert conn.recv(2) == b"ok"

