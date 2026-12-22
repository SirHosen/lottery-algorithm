"""Audit-first, source-preserving merge of native tab-separated draw files."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from .parser import (
    ACTIVE_DATA_PATH,
    DrawRecord,
    audit_data_quality,
    file_sha256,
    format_records_markdown,
    load_records,
)


def _identity(record: DrawRecord) -> tuple[str, str, str, str]:
    """Native row identity; source-local row numbers may restart by design."""
    return record.tanggal, record.hari, record.pasaran, record.result


def build_active_dataset(
    sources: Sequence[Path], destination: Path = ACTIVE_DATA_PATH,
) -> dict[str, Any]:
    """Validate then atomically build a continuous active file, never mutate sources.

    Every source must pass the existing audit. Period gaps, malformed rows,
    duplicate periods with conflicting metadata, and source/destination aliases
    are rejected before the destination is replaced.
    """
    if not sources:
        raise ValueError("Minimal satu sumber rekap diperlukan.")
    paths = [Path(path) for path in sources]
    destination = Path(destination)
    resolved_destination = destination.resolve()
    if any(path.resolve() == resolved_destination for path in paths):
        raise ValueError("Destination tidak boleh sama dengan salah satu sumber; sumber harus tetap utuh.")

    source_manifest: list[dict[str, str]] = []
    by_period: dict[int, DrawRecord] = {}
    for path in paths:
        quality = audit_data_quality(path)
        if not quality["quality_ok"] or quality["duplicate_period_ids"]:
            raise ValueError(f"Sumber tidak lolos audit: {path}: {quality}")
        source_manifest.append({
            "path": str(path),
            "sha256": str(quality["sha256"]),
            "n_records": str(quality["n_records"]),
            "period_range": str(quality["period_range"]),
        })
        for record in load_records(path):
            previous = by_period.get(record.periode)
            if previous is not None:
                if _identity(previous) != _identity(record):
                    raise ValueError(
                        f"Konflik periode {record.periode}: "
                        f"{previous.result}/{previous.pasaran} vs {record.result}/{record.pasaran}"
                    )
                continue
            by_period[record.periode] = record

    periods = sorted(by_period)
    if not periods:
        raise ValueError("Semua sumber kosong; tidak ada dataset aktif yang dapat dibuat.")
    missing = sorted(set(range(periods[0], periods[-1] + 1)) - set(periods))
    if missing:
        raise ValueError(f"Gabungan memiliki {len(missing)} periode hilang, pertama: {missing[:10]}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    content = format_records_markdown(list(by_period.values()))
    fd, temp_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent,
    )
    temporary = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        # Validate actual bytes and full metadata before atomically replacing any existing active file.
        checked = load_records(temporary)
        if [r.periode for r in checked] != periods or any(
            _identity(record) != _identity(by_period[record.periode]) for record in checked
        ):
            raise ValueError("Verifikasi dataset aktif gagal sebelum aktivasi.")
        current_hashes = {item["path"]: file_sha256(Path(item["path"])) for item in source_manifest}
        if any(current_hashes[item["path"]] != item["sha256"] for item in source_manifest):
            raise ValueError("Sumber berubah selama merge; aktivasi dibatalkan agar asal data tidak ambigu.")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "destination": str(destination),
        "n_records": len(checked),
        "range": [periods[0], periods[-1]],
        "sha256": file_sha256(destination),
        "sources": source_manifest,
        "sources_unchanged": True,
    }
