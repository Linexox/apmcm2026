"""Data contracts shared by the Problem C data-loading helpers.

The module deliberately contains only small, immutable descriptions of the
raw data.  Parsing and validation live in :mod:`apmcm2026.io_utils`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, TypeAlias

CsvValue: TypeAlias = str | None
CsvRow: TypeAlias = Mapping[str, CsvValue]


ACOUSTICS_FIELDS: tuple[str, ...] = (
    "Date",
    "Location",
    "CallType",
    "Duration",
    "F01",
    "F02",
    "Fpeak",
    "Q25",
    "Q50",
    "Q75",
    "PulseRate",
)

PLAYBACK_FIELDS: tuple[str, ...] = (
    "Date",
    "expID",
    "Context",
    "Type",
    "CallType",
    "PlaybackTrack",
    "Distance",
    "Npenguins",
    "ResponseYesNo",
    "HeadsUpYesNo",
    "HeadsUpLatency",
    "HeadsUpDuration",
    "ApproachYesNo",
    "ApproachLatency",
    "ApproachDuration",
    "ApproachRelDist",
    "VocalYesNo",
    "VocalLatency",
    "VocalNcallsBefore",
    "VocalNcalls",
    "VocalRelNCalls",
    "VR1",
    "VR2",
    "VR3",
    "VR4",
    "VR5",
    "VR6",
    "VR7",
    "VR8",
    "VR9",
    "VR10",
    "VR11",
    "VR12",
    "VR13",
    "VR14",
    "VR15",
    "VR16",
    "VR17",
    "VR18",
    "VR19",
)

CALL_TYPES: frozenset[str] = frozenset({"flat", "mod", "tv"})
PLAYBACK_CALL_TYPES: frozenset[str] = CALL_TYPES | {"control"}
PROPAGATION_METRICS: frozenset[str] = frozenset(
    {"spectrogram", "amplitude_spectrum", "amplitude_envelope"}
)


@dataclass(frozen=True)
class DatasetSchema:
    """Required fields and categorical values for one raw CSV dataset."""

    name: str
    required_fields: tuple[str, ...]
    categories: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def category_map(self) -> Mapping[str, frozenset[str]]:
        return MappingProxyType(
            {field: frozenset(values) for field, values in self.categories}
        )


ACOUSTICS_SCHEMA = DatasetSchema(
    name="acoustics",
    required_fields=ACOUSTICS_FIELDS,
    categories=(
        ("Location", ("FalseBay", "Seapoint")),
        ("CallType", tuple(sorted(CALL_TYPES))),
    ),
)

PLAYBACK_SCHEMA = DatasetSchema(
    name="playbacks",
    required_fields=PLAYBACK_FIELDS,
    categories=(
        ("Context", ("after", "commuting", "searching")),
        ("Type", ("call", "control")),
        ("CallType", tuple(sorted(PLAYBACK_CALL_TYPES))),
        ("ResponseYesNo", ("0", "1")),
        ("HeadsUpYesNo", ("0", "1")),
        ("ApproachYesNo", ("0", "1")),
        ("VocalYesNo", ("0", "1")),
    ),
)


_PROPAGATION_FILE_NAMES: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("flat", "spectrogram"): "Data03_correlation1m_flat_call_spectrogram.csv",
        ("mod", "spectrogram"): "Data04_correlation1m_modulated_call_spectrogram.csv",
        ("tv", "spectrogram"): "Data05_correlation1m_twovoice_call_spectrogram.csv",
        ("flat", "amplitude_spectrum"): "Data06_correlation1m_flat_call_amplitude_spectrum.csv",
        ("mod", "amplitude_spectrum"): "Data07_correlation1m_modulated_call_amplitude_spectrum.csv",
        ("tv", "amplitude_spectrum"): "Data08_correlation1m_twovoice_call_amplitude_spectrum.csv",
        ("flat", "amplitude_envelope"): "Data09_correlation1m_flat_call_envelope.csv",
        ("mod", "amplitude_envelope"): "Data10_correlation1m_modulated_call_envelope.csv",
        ("tv", "amplitude_envelope"): "Data11_correlation1m_twovoice_call_envelope.csv",
    }
)


@dataclass(frozen=True)
class RawDataPaths:
    """Configurable paths to the supplied raw data files."""

    project_root: Path
    raw_dir: Path

    @property
    def acoustics(self) -> Path:
        return self.raw_dir / "Data01_AfricanPenguins_seasurface_calls_acoustics.csv"

    @property
    def playbacks(self) -> Path:
        return self.raw_dir / "Data02_AfricanPenguins_playbacks_data.csv"

    @property
    def propagation_files(self) -> Mapping[tuple[str, str], Path]:
        return MappingProxyType(
            {
                key: self.raw_dir / filename
                for key, filename in _PROPAGATION_FILE_NAMES.items()
            }
        )

    @property
    def propagation(self) -> Mapping[tuple[str, str], Path]:
        """Alias for :attr:`propagation_files` used by model code."""

        return self.propagation_files


@dataclass(frozen=True)
class CsvTable:
    """A materialized CSV table with normalized cell values."""

    source: Path
    fields: tuple[str, ...]
    rows: tuple[CsvRow, ...]

    @property
    def fieldnames(self) -> tuple[str, ...]:
        """Compatibility spelling for callers familiar with ``csv.DictReader``."""

        return self.fields


@dataclass(frozen=True)
class PropagationRecord:
    """One observation from a wide propagation-correlation matrix."""

    call_type: str
    metric: str
    distance_m: float
    replicate: int
    correlation: float | None


__all__ = [
    "ACOUSTICS_FIELDS",
    "ACOUSTICS_SCHEMA",
    "CALL_TYPES",
    "CsvRow",
    "CsvTable",
    "CsvValue",
    "DatasetSchema",
    "PLAYBACK_FIELDS",
    "PLAYBACK_SCHEMA",
    "PLAYBACK_CALL_TYPES",
    "PROPAGATION_METRICS",
    "PropagationRecord",
    "RawDataPaths",
]
