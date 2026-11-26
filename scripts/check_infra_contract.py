#!/usr/bin/env python3
"""Read-only smoke check for the Problem C raw-data contracts."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from apmcm2026.io_utils import raw_data_paths, read_acoustics, read_playbacks  # noqa: E402
from apmcm2026.io_utils import propagation_csv_to_long  # noqa: E402


def main() -> int:
    paths = raw_data_paths(PROJECT_ROOT)
    acoustics = read_acoustics(paths.acoustics)
    playbacks = read_playbacks(paths.playbacks)
    print(f"acoustics: {len(acoustics.rows)} rows, {len(acoustics.fields)} fields")
    print(f"playbacks: {len(playbacks.rows)} rows, {len(playbacks.fields)} fields")

    total_records = 0
    for (call_type, metric), path in sorted(paths.propagation_files.items()):
        records = propagation_csv_to_long(path, call_type=call_type, metric=metric)
        total_records += len(records)
        distances = sorted({record.distance_m for record in records})
        print(
            f"propagation {call_type}/{metric}: {len(records)} records, "
            f"distances={','.join(f'{distance:g}m' for distance in distances)}"
        )
    print(f"propagation total: {total_records} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
