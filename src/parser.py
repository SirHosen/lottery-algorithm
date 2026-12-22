"""Parser dan manajemen data untuk dataset aktif (`rekap angka aktif.md`)."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ACTIVE_DATA_PATH = Path(__file__).resolve().parent.parent / "rekap angka aktif.md"
DEFAULT_DATA_PATH = ACTIVE_DATA_PATH

HARI_ID = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

BULAN_EN = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


@dataclass(frozen=True)
class DrawRecord:
    no: int
    tanggal: str
    hari: str
    pasaran: str
    periode: int
    result: str

    @property
    def val(self) -> int:
        return int(self.result)

    @property
    def digits(self) -> tuple[int, int, int, int]:
        return (
            int(self.result[0]),
            int(self.result[1]),
            int(self.result[2]),
            int(self.result[3]),
        )

    @property
    def head_2d(self) -> str:
        return self.result[:2]

    @property
    def mid_2d(self) -> str:
        return self.result[1:3]

    @property
    def tail_2d(self) -> str:
        return self.result[2:]


def validate_result(result: str) -> str:
    """Validasi string angka 4 digit (0000-9999)."""
    cleaned = result.strip()
    if not re.fullmatch(r"\d{4}", cleaned):
        raise ValueError(f"Result harus tepat 4 digit angka (0000-9999), diterima: {result!r}")
    return cleaned


def find_malformed_lines(path: Path = DEFAULT_DATA_PATH) -> list[dict[str, Any]]:
    """Deteksi baris non-kosong/non-header yang memiliki < 5 kolom."""
    malformed: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.lower().startswith("no."):
            continue
        parts = re.split(r"\t+", line)
        if len(parts) < 5:
            parts = re.split(r"\s{2,}", line)
        if len(parts) < 5:
            malformed.append({"line": line_no, "content": line[:60]})
    return malformed


def load_records(path: Path = DEFAULT_DATA_PATH) -> list[DrawRecord]:
    """Muat semua data dari file rekap tab-separated dan urutkan kronologis (periode terkecil ke terbesar)."""
    if not path.exists():
        raise FileNotFoundError(f"File data tidak ditemukan: {path}")

    records: list[DrawRecord] = []
    seen_periods: set[int] = set()

    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.lower().startswith("no."):
            continue
        parts = re.split(r"\t+", line)
        if len(parts) < 5:
            # Fallback jika dipisahkan >= 2 spasi
            parts = re.split(r"\s{2,}", line)
        if len(parts) < 5:
            continue

        no = int(parts[0].strip())
        tanggal = parts[1].strip()
        hari = parts[2].strip()
        pasaran = parts[3].strip()
        result = validate_result(parts[4].strip())

        m = re.search(r"(\d+)$", pasaran)
        periode = int(m.group(1)) if m else no

        if periode in seen_periods:
            raise ValueError(f"Periode duplikat ditemukan pada baris {line_no}: {pasaran}")
        seen_periods.add(periode)

        records.append(
            DrawRecord(
                no=no,
                tanggal=tanggal,
                hari=hari,
                pasaran=pasaran,
                periode=periode,
                result=result,
            )
        )

    # Urutkan dari periode paling lama -> paling baru
    records.sort(key=lambda r: r.periode)
    return records


def file_sha256(path: Path = DEFAULT_DATA_PATH) -> str:
    """Hitung hash SHA-256 berkas data untuk jejak audit & reproduksibilitas (Lampiran B & E)."""
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_data_quality(path: Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """Pemeriksaan kualitas dataset sesuai checklist Lampiran B Edisi 2.0."""
    records = load_records(path)
    leading_zero_count = sum(1 for r in records if r.result.startswith("0"))
    gaps = []
    for i in range(1, len(records)):
        diff = records[i].periode - records[i - 1].periode
        if diff != 1:
            gaps.append({"from": records[i - 1].periode, "to": records[i].periode, "diff": diff})

    malformed_lines = find_malformed_lines(path)

    return {
        "file_path": str(path),
        "sha256": file_sha256(path),
        "n_records": len(records),
        "all_length_4_digits": all(bool(re.fullmatch(r"\d{4}", r.result)) for r in records),
        "leading_zero_preserved_count": leading_zero_count,
        "duplicate_period_ids": 0,  # load_records sudah menolak duplikat
        "period_gaps": gaps,
        "malformed_lines": malformed_lines,
        "period_range": f"{records[0].pasaran} -> {records[-1].pasaran}" if records else "",
        "date_range": f"{records[0].tanggal} -> {records[-1].tanggal}" if records else "",
        "quality_ok": not gaps and not malformed_lines and len(records) > 0,
    }


def format_records_markdown(records: Iterable[DrawRecord], block_size: int = 10) -> str:
    """Format ulang daftar DrawRecord (newest-first) ke format tabel tab-separated rekap aktif."""
    desc = sorted(records, key=lambda r: r.periode, reverse=True)
    header = "No.\tTanggal\tHari\tPasaran\tResult"
    lines: list[str] = []

    for idx, rec in enumerate(desc, start=1):
        if (idx - 1) % block_size == 0:
            if lines:
                lines.append("")
            lines.append(header)
        lines.append(f"{idx}\t{rec.tanggal}\t{rec.hari}\t{rec.pasaran}\t{rec.result}")

    return "\n".join(lines) + "\n"


def _sanitize_field(value: str, field_name: str) -> str:
    cleaned = re.sub(r"[\t\r\n]+", " ", value).strip()
    if not cleaned:
        raise ValueError(f"Field {field_name} tidak boleh kosong.")
    return cleaned


def add_record(
    result: str,
    path: Path = DEFAULT_DATA_PATH,
    tanggal: str | None = None,
    hari: str | None = None,
    pasaran: str | None = None,
    expected_periode: int | None = None,
) -> DrawRecord:
    """Tambahkan 1 hasil keluaran baru secara atomik ke file rekap dengan periode auto-increment."""
    clean_result = validate_result(result)
    malformed = find_malformed_lines(path)
    if malformed:
        raise ValueError(
            f"File rekap memiliki baris rusak ({malformed[:3]}); perbaiki dulu agar tidak terhapus saat penyimpanan."
        )
    existing = load_records(path)
    existing_periods = {r.periode for r in existing}

    if existing:
        last = existing[-1]
        prefix_match = re.match(r"^(.*?)(\d+)$", last.pasaran)
        prefix = prefix_match.group(1) if prefix_match else "GWIN - "
        next_periode = last.periode + 1
    else:
        prefix = "GWIN - "
        next_periode = 1

    now = datetime.now()
    if tanggal is None:
        tanggal = f"{now.day:02d} {BULAN_EN[now.month]} {now.year}"
    else:
        tanggal = _sanitize_field(tanggal, "tanggal")
    if hari is None:
        hari = HARI_ID[now.weekday()]
    else:
        hari = _sanitize_field(hari, "hari")
    if pasaran is None:
        pasaran = f"{prefix}{next_periode}"
    else:
        pasaran = _sanitize_field(pasaran, "pasaran")
        m = re.search(r"(\d+)$", pasaran)
        if not m:
            raise ValueError(f"Label pasaran harus diakhiri nomor periode (contoh: 'GWIN - 414'), diterima: {pasaran!r}")
        next_periode = int(m.group(1))

    if expected_periode is not None and next_periode != expected_periode:
        raise ValueError(
            f"Periode eksplisit {next_periode} tidak cocok dengan target pre-draw {expected_periode}; "
            "penyimpanan dan penyelesaian ledger dibatalkan tanpa mengubah data."
        )

    if next_periode in existing_periods:
        raise ValueError(f"Periode {next_periode} ({pasaran}) sudah ada di rekap; tidak boleh duplikat.")

    new_rec = DrawRecord(
        no=1,
        tanggal=tanggal,
        hari=hari,
        pasaran=pasaran,
        periode=next_periode,
        result=clean_result,
    )

    updated = existing + [new_rec]
    content = format_records_markdown(updated)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return new_rec
