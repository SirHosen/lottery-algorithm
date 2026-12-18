"""Parser dan manajemen data untuk `rekap angka.md`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "rekap angka.md"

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


def load_records(path: Path = DEFAULT_DATA_PATH) -> list[DrawRecord]:
    """Muat semua data dari `rekap angka.md` dan urutkan kronologis (periode terkecil ke terbesar)."""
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


def format_records_markdown(records: Iterable[DrawRecord], block_size: int = 10) -> str:
    """Format ulang daftar DrawRecord (newest-first) ke format tabel tab-separated `rekap angka.md`."""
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
) -> DrawRecord:
    """Tambahkan 1 hasil keluaran baru ke `rekap angka.md` dengan periode auto-increment."""
    clean_result = validate_result(result)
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
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)
    return new_rec
