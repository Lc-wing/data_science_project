"""Canonical paths, 3D route-grid specifications, spatial constants, splits & SHA-256 helpers."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RANDOM_SEED: int = 42
REPORT_PDF_NAME: str = "CS482_GroupX_LowAltitudeAirspaceGrid.pdf"

# Layer 2: KBTP (Pittsburgh-Butler Regional Airport) runway-aligned metric origin
# Tuple layout: (lat_deg, lon_deg, elev_m) and Runway 08/26 true heading (deg)
KBTP_ORIGIN: tuple[float, float, float] = (40.7766, -79.9508, 380.4)
KBTP_RUNWAY_HEADING_DEG: float = 79.0

# Layer 3: Hengqin-Macao cross-border transfer domain
# Bounding box layout: (lon_min, lat_min, lon_max, lat_max)
HENGQIN_MACAO_BBOX: tuple[float, float, float, float] = (113.49, 22.09, 113.60, 22.22)
HENGQIN_MACAO_CRS: str = "EPSG:32649"
HENGQIN_H3_RES: int = 8
HENGQIN_ALT_BANDS_M: tuple[tuple[float, float], ...] = (
    (0.0, 60.0),
    (60.0, 120.0),
    (120.0, 300.0),
)

# Layer 1: Core FAA LAANC terminal hub airports & chronological split contracts
FAA_HUB_AIRPORTS: tuple[str, ...] = ("PIT", "AGC", "MIA", "SAN", "JFK", "SFO", "BOS")
TRAJAIR_SPLIT_COUNTS: tuple[int, int, int] = (77, 17, 17)


@dataclass(frozen=True)
class FAASplitQuarters(Mapping[str, str]):
    """Immutable chronological split specification for FAA UAS Sightings (dict & attr access)."""

    train_max: str = "FY24_Q4"
    val_fy: str = "FY25"
    test_fy: str = "FY26"

    def _as_dict(self) -> dict[str, str]:
        return {
            "train_max": self.train_max,
            "val_fy": self.val_fy,
            "test_fy": self.test_fy,
        }

    def __getitem__(self, key: str) -> str:
        return self._as_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._as_dict())

    def __len__(self) -> int:
        return 3


FAA_SPLIT_QUARTERS: FAASplitQuarters = FAASplitQuarters()


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical filesystem directory layout for `plan_7_airspace_grid`."""

    root: Path = PROJECT_ROOT
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    interim_dir: Path = PROJECT_ROOT / "data" / "interim"
    frozen_dir: Path = PROJECT_ROOT / "data" / "frozen"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    figures_dir: Path = PROJECT_ROOT / "outputs" / "figures"
    metrics_dir: Path = PROJECT_ROOT / "outputs" / "metrics"
    predictions_dir: Path = PROJECT_ROOT / "outputs" / "predictions"
    tables_dir: Path = PROJECT_ROOT / "outputs" / "tables"
    report_dir: Path = PROJECT_ROOT / "report"

    def __post_init__(self) -> None:
        resolved_root = Path(self.root).resolve()
        object.__setattr__(self, "root", resolved_root)
        default_root = PROJECT_ROOT.resolve()
        if resolved_root != default_root:
            defaults = {
                "raw_dir": (default_root / "data" / "raw", resolved_root / "data" / "raw"),
                "interim_dir": (
                    default_root / "data" / "interim",
                    resolved_root / "data" / "interim",
                ),
                "frozen_dir": (default_root / "data" / "frozen", resolved_root / "data" / "frozen"),
                "outputs_dir": (default_root / "outputs", resolved_root / "outputs"),
                "figures_dir": (
                    default_root / "outputs" / "figures",
                    resolved_root / "outputs" / "figures",
                ),
                "metrics_dir": (
                    default_root / "outputs" / "metrics",
                    resolved_root / "outputs" / "metrics",
                ),
                "predictions_dir": (
                    default_root / "outputs" / "predictions",
                    resolved_root / "outputs" / "predictions",
                ),
                "tables_dir": (
                    default_root / "outputs" / "tables",
                    resolved_root / "outputs" / "tables",
                ),
                "report_dir": (default_root / "report", resolved_root / "report"),
            }
            for attr, (orig_default, reanchored) in defaults.items():
                current = Path(getattr(self, attr))
                if current == orig_default:
                    object.__setattr__(self, attr, reanchored)
                else:
                    object.__setattr__(self, attr, current)

    @classmethod
    def from_root(cls, root: Path | None = None) -> ProjectPaths:
        """Build `ProjectPaths` anchored at `root` (or `PROJECT_ROOT` when `root` is `None`)."""
        base = Path(root).resolve() if root is not None else PROJECT_ROOT.resolve()
        outputs = base / "outputs"
        return cls(
            root=base,
            raw_dir=base / "data" / "raw",
            interim_dir=base / "data" / "interim",
            frozen_dir=base / "data" / "frozen",
            outputs_dir=outputs,
            figures_dir=outputs / "figures",
            metrics_dir=outputs / "metrics",
            predictions_dir=outputs / "predictions",
            tables_dir=outputs / "tables",
            report_dir=base / "report",
        )

    def ensure_dirs(self) -> None:
        """Create all canonical data, outputs, and report directories on demand."""
        for directory in (
            self.raw_dir,
            self.interim_dir,
            self.frozen_dir,
            self.outputs_dir,
            self.figures_dir,
            self.metrics_dir,
            self.predictions_dir,
            self.tables_dir,
            self.report_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Grid3DSpec:
    """Voxel geometry, airborne filter, and temporal binning contract for KBTP 3D route grids."""

    dx_km: float = 0.8
    dy_km: float = 0.8
    x_bounds_km: tuple[float, float] = (-4.8, 5.6)
    y_bounds_km: tuple[float, float] = (-3.2, 4.0)
    z_bands_m: tuple[tuple[float, float], ...] = (
        (50.0, 350.0),
        (350.0, 650.0),
        (650.0, 1200.0),
    )
    min_airborne_agl_m: float = 50.0
    min_airborne_speed_ms: float = 15.0
    window_minutes: int = 15
    active_hours: tuple[int, int] = (7, 21)

    def __post_init__(self) -> None:
        if self.dx_km <= 0.0 or self.dy_km <= 0.0:
            raise ValueError("Grid cell dimensions dx_km and dy_km must be strictly positive.")
        raw_nx = (self.x_bounds_km[1] - self.x_bounds_km[0]) / self.dx_km
        raw_ny = (self.y_bounds_km[1] - self.y_bounds_km[0]) / self.dy_km
        if round(raw_nx) <= 0 or abs(raw_nx - round(raw_nx)) > 1e-9:
            raise ValueError(f"x_bounds_km {self.x_bounds_km} not evenly divisible by {self.dx_km}")
        if round(raw_ny) <= 0 or abs(raw_ny - round(raw_ny)) > 1e-9:
            raise ValueError(f"y_bounds_km {self.y_bounds_km} not evenly divisible by {self.dy_km}")
        if not self.z_bands_m:
            raise ValueError("z_bands_m must specify at least one vertical altitude band.")

    @property
    def nx(self) -> int:
        """Number of grid columns along the runway-aligned X axis (`13` by default)."""
        return int(round((self.x_bounds_km[1] - self.x_bounds_km[0]) / self.dx_km))

    @property
    def ny(self) -> int:
        """Number of grid rows along the cross-runway Y axis (`9` by default)."""
        return int(round((self.y_bounds_km[1] - self.y_bounds_km[0]) / self.dy_km))

    @property
    def nz(self) -> int:
        """Number of vertical altitude bands (`3` by default)."""
        return len(self.z_bands_m)

    @property
    def total_candidate_cells(self) -> int:
        """Total candidate 3D voxels in the grid (`nx * ny * nz == 351` by default)."""
        return self.nx * self.ny * self.nz


GRID_3D_SPEC: Grid3DSpec = Grid3DSpec()


def sha256_bytes(payload: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a byte sequence."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file streamed in 64 KiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now_iso() -> str:
    """Return the current UTC timestamp in second-precision ISO-8601 format."""
    return datetime.now(UTC).isoformat(timespec="seconds")


__all__ = [
    "FAA_HUB_AIRPORTS",
    "FAA_SPLIT_QUARTERS",
    "FAASplitQuarters",
    "GRID_3D_SPEC",
    "Grid3DSpec",
    "HENGQIN_ALT_BANDS_M",
    "HENGQIN_H3_RES",
    "HENGQIN_MACAO_BBOX",
    "HENGQIN_MACAO_CRS",
    "KBTP_ORIGIN",
    "KBTP_RUNWAY_HEADING_DEG",
    "PROJECT_ROOT",
    "ProjectPaths",
    "RANDOM_SEED",
    "REPORT_PDF_NAME",
    "TRAJAIR_SPLIT_COUNTS",
    "sha256_bytes",
    "sha256_file",
    "utc_now_iso",
]
