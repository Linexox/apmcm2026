"""Small, dependency-free readers and validators for the raw Problem C data."""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

from .schemas import (
    ACOUSTICS_SCHEMA,
    CALL_TYPES,
    CsvRow,
    CsvTable,
    DatasetSchema,
    PLAYBACK_SCHEMA,
    PROPAGATION_METRICS,
    PropagationRecord,
    RawDataPaths,
)


class DataContractError(ValueError):
    """Raised when an input file violates a declared data contract."""


_MISSING_TOKENS = frozenset({"", "NA", "N/A", "NULL", "NAN", "NONE"})
_DISTANCE_HEADER = re.compile(r"^([0-9]+(?:\.[0-9]+)?)m$", re.IGNORECASE)


def normalize_missing(value: str | None) -> str | None:
    """Trim a CSV cell and map the supported missing markers to ``None``."""

    if value is None:
        return None
    cleaned = value.strip()
    if cleaned.upper() in _MISSING_TOKENS:
        return None
    return cleaned


def resolve_project_root(start: str | os.PathLike[str] | None = None) -> Path:
    """Find the repository root from an explicit path or the current directory.

    ``APMCM2026_ROOT`` is honored when no explicit path is supplied.  A root is
    recognized by the presence of both ``pyproject.toml`` and ``data/raw``.
    """

    configured = start if start is not None else os.environ.get("APMCM2026_ROOT")
    candidate = Path(configured or Path.cwd()).expanduser()
    if candidate.is_file():
        candidate = candidate.parent
    candidate = candidate.resolve()
    for directory in (candidate, *candidate.parents):
        if (directory / "pyproject.toml").is_file() and (
            directory / "data" / "raw"
        ).is_dir():
            return directory
    raise FileNotFoundError(
        "Could not locate the apmcm2026 project root from "
        f"{candidate}. Expected pyproject.toml and data/raw."
    )


def raw_data_paths(root: str | os.PathLike[str] | None = None) -> RawDataPaths:
    """Return configured paths for all supplied raw CSV files."""

    project_root = resolve_project_root(root)
    raw_dir = project_root / "data" / "raw"
    return RawDataPaths(project_root=project_root, raw_dir=raw_dir)


def _open_csv(path: Path):
    try:
        return path.open("r", encoding="utf-8-sig", newline="")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"CSV file does not exist: {path}") from exc


def iter_csv_rows(
    path: str | os.PathLike[str],
) -> Iterator[Mapping[str, str | None]]:
    """Yield normalized rows without materializing the complete CSV file."""

    source = Path(path)
    with _open_csv(source) as handle:
        reader = csv.reader(handle)
        try:
            raw_fields = next(reader)
        except StopIteration as exc:
            raise DataContractError(f"CSV file is empty: {source}") from exc
        fields = _validate_header(raw_fields, source)
        for values in reader:
            line_number = reader.line_num
            if len(values) != len(fields):
                raise DataContractError(
                    f"{source}: row ending at line {line_number} has "
                    f"{len(values)} fields, expected {len(fields)}."
                )
            row = {field: normalize_missing(value) for field, value in zip(fields, values)}
            yield MappingProxyType(row)


def read_csv_table(path: str | os.PathLike[str]) -> CsvTable:
    """Read a CSV into a normalized, immutable table representation."""

    source = Path(path)
    with _open_csv(source) as handle:
        reader = csv.reader(handle)
        try:
            raw_fields = next(reader)
        except StopIteration as exc:
            raise DataContractError(f"CSV file is empty: {source}") from exc
        fields = _validate_header(raw_fields, source)
        rows: list[CsvRow] = []
        for values in reader:
            line_number = reader.line_num
            if len(values) != len(fields):
                raise DataContractError(
                    f"{source}: row ending at line {line_number} has "
                    f"{len(values)} fields, expected {len(fields)}."
                )
            row = {field: normalize_missing(value) for field, value in zip(fields, values)}
            rows.append(MappingProxyType(row))
    return CsvTable(source=source, fields=fields, rows=tuple(rows))


def read_csv(path: str | os.PathLike[str]) -> CsvTable:
    """Short alias for :func:`read_csv_table`."""

    return read_csv_table(path)


def read_validated_csv(
    path: str | os.PathLike[str], schema: DatasetSchema
) -> CsvTable:
    """Read a CSV and apply its required-field and category contract."""

    table = read_csv_table(path)
    validate_dataset(table, schema)
    return table


def validate_required_fields(
    table: CsvTable, required_fields: Sequence[str], *, dataset_name: str | None = None
) -> None:
    """Raise a clear error when required columns are absent."""

    missing = tuple(field for field in required_fields if field not in table.fields)
    if missing:
        label = dataset_name or str(table.source)
        raise DataContractError(
            f"{label}: missing required field(s): {', '.join(missing)}."
        )


def validate_fields(
    table: CsvTable, required_fields: Sequence[str], *, dataset_name: str | None = None
) -> None:
    """Alias for :func:`validate_required_fields` with a concise public name."""

    validate_required_fields(table, required_fields, dataset_name=dataset_name)


def validate_categories(
    table: CsvTable,
    categories: Mapping[str, Sequence[str]],
    *,
    dataset_name: str | None = None,
) -> None:
    """Validate non-missing values against allowed categories by field."""

    label = dataset_name or str(table.source)
    for field, allowed_values in categories.items():
        if field not in table.fields:
            raise DataContractError(f"{label}: category field is absent: {field}.")
        allowed = frozenset(allowed_values)
        observed = {
            value
            for row in table.rows
            if (value := row[field]) is not None
        }
        unexpected = tuple(sorted(observed - allowed))
        if unexpected:
            expected = ", ".join(sorted(allowed))
            raise DataContractError(
                f"{label}: field {field!r} contains unsupported value(s) "
                f"{', '.join(unexpected)}. Expected one of: {expected}."
            )


def validate_dataset(table: CsvTable, schema: DatasetSchema) -> None:
    """Apply the complete schema contract at the CSV boundary."""

    validate_required_fields(table, schema.required_fields, dataset_name=schema.name)
    validate_categories(
        table,
        schema.category_map(),
        dataset_name=schema.name,
    )


def read_acoustics(path: str | os.PathLike[str]) -> CsvTable:
    """Read and validate the acoustic-call dataset."""

    return read_validated_csv(path, ACOUSTICS_SCHEMA)


def read_playbacks(path: str | os.PathLike[str]) -> CsvTable:
    """Read and validate the playback dataset."""

    return read_validated_csv(path, PLAYBACK_SCHEMA)


def _validate_header(raw_fields: Sequence[str], source: Path) -> tuple[str, ...]:
    fields = tuple(normalize_missing(field) for field in raw_fields)
    if any(field is None for field in fields):
        raise DataContractError(f"{source}: header contains an empty field name.")
    if len(set(fields)) != len(fields):
        duplicates = sorted({field for field in fields if fields.count(field) > 1})
        raise DataContractError(
            f"{source}: header contains duplicate field(s): {', '.join(duplicates)}."
        )
    return tuple(field for field in fields if field is not None)


def _parse_correlation(
    value: str | None,
    *,
    source: Path,
    replicate: int,
    distance_field: str,
) -> float | None:
    if value is None:
        return None
    try:
        correlation = float(value)
    except ValueError as exc:
        raise DataContractError(
            f"{source}: replicate {replicate}, field {distance_field!r} "
            f"is not numeric: {value!r}."
        ) from exc
    if not -1.0 <= correlation <= 1.0:
        raise DataContractError(
            f"{source}: replicate {replicate}, field {distance_field!r} "
            f"has correlation {correlation}, outside [-1, 1]."
        )
    return correlation


def _propagation_columns(table: CsvTable) -> tuple[tuple[str, float], ...]:
    columns: list[tuple[str, float]] = []
    seen_distances: set[float] = set()
    for field in table.fields:
        match = _DISTANCE_HEADER.fullmatch(field.strip())
        if match is None:
            raise DataContractError(
                f"{table.source}: propagation field {field!r} must be a distance "
                "header such as '4m' or '128m'."
            )
        distance = float(match.group(1))
        if distance in seen_distances:
            raise DataContractError(
                f"{table.source}: duplicate propagation distance {distance:g}m."
            )
        seen_distances.add(distance)
        columns.append((field, distance))
    if not columns:
        raise DataContractError(f"{table.source}: propagation matrix has no distance columns.")
    return tuple(columns)


def iter_propagation_long(
    table: CsvTable,
    *,
    call_type: str,
    metric: str,
) -> Iterator[PropagationRecord]:
    """Yield long-form records from one propagation-correlation matrix."""

    if call_type not in CALL_TYPES:
        allowed = ", ".join(sorted(CALL_TYPES))
        raise DataContractError(
            f"Unsupported propagation call type {call_type!r}. Expected: {allowed}."
        )
    if metric not in PROPAGATION_METRICS:
        allowed = ", ".join(sorted(PROPAGATION_METRICS))
        raise DataContractError(
            f"Unsupported propagation metric {metric!r}. Expected: {allowed}."
        )
    columns = _propagation_columns(table)
    for replicate, row in enumerate(table.rows, start=1):
        for field, distance in columns:
            yield PropagationRecord(
                call_type=call_type,
                metric=metric,
                distance_m=distance,
                replicate=replicate,
                correlation=_parse_correlation(
                    row[field],
                    source=table.source,
                    replicate=replicate,
                    distance_field=field,
                ),
            )


def propagation_matrix_to_long(
    table: CsvTable,
    *,
    call_type: str,
    metric: str,
) -> tuple[PropagationRecord, ...]:
    """Materialize :func:`iter_propagation_long` for downstream analyses."""

    return tuple(iter_propagation_long(table, call_type=call_type, metric=metric))


def propagation_csv_to_long(
    path: str | os.PathLike[str],
    *,
    call_type: str,
    metric: str,
) -> tuple[PropagationRecord, ...]:
    """Read one propagation matrix and return its normalized long form."""

    return propagation_matrix_to_long(
        read_csv_table(path), call_type=call_type, metric=metric
    )


__all__ = [
    "DataContractError",
    "iter_csv_rows",
    "iter_propagation_long",
    "normalize_missing",
    "propagation_csv_to_long",
    "propagation_matrix_to_long",
    "raw_data_paths",
    "read_acoustics",
    "read_csv",
    "read_csv_table",
    "read_playbacks",
    "read_validated_csv",
    "resolve_project_root",
    "validate_categories",
    "validate_dataset",
    "validate_fields",
    "validate_required_fields",
]
