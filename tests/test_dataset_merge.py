"""Regression contracts for audited, source-preserving native-data merge."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from src.parser import DEFAULT_DATA_PATH, ACTIVE_DATA_PATH, load_records
from src.data_merge import build_active_dataset


class DatasetMergeContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.original = self.root / "rekap angka.md"
        self.extension = self.root / "rekap angka 2.md"
        self.output = self.root / "rekap angka aktif.md"
        self.original.write_text(
            "No.\tTanggal\tHari\tPasaran\tResult\n"
            "1\t18 Dec 2026\tJumat\tGWIN - 414\t4698\n"
            "2\t18 Dec 2026\tJumat\tGWIN - 413\t0975\n"
            "\nNo.\tTanggal\tHari\tPasaran\tResult\n"
            "3\t18 Dec 2026\tJumat\tGWIN - 412\t3107\n",
            encoding="utf-8",
        )
        self.extension.write_text(
            "\nNo.\tTanggal\tHari\tPasaran\tResult\n"
            "1\t18 Dec 2026\tJumat\tGWIN - 416\t1818\n"
            "2\t18 Dec 2026\tJumat\tGWIN - 415\t0928\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_merge_preserves_source_bytes_leading_zeros_and_unique_periods(self):
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        before = {path: digest(path) for path in (self.original, self.extension)}
        summary = build_active_dataset([self.original, self.extension], self.output)
        records = load_records(self.output)
        self.assertEqual([record.periode for record in records], [412, 413, 414, 415, 416])
        self.assertEqual([record.result for record in records], ["3107", "0975", "4698", "0928", "1818"])
        # Penomoran file newest-first; loader mengurutkan periodenya oldest-first.
        physical_rows = [line for line in self.output.read_text(encoding="utf-8").splitlines() if line[:1].isdigit()]
        self.assertEqual([int(line.split("\t", 1)[0]) for line in physical_rows], [1, 2, 3, 4, 5])
        self.assertEqual([record.no for record in records], [5, 4, 3, 2, 1])
        for path, expected in before.items():
            self.assertEqual(digest(path), expected)
        self.assertEqual(summary["n_records"], 5)
        self.assertEqual(summary["range"], [412, 416])
        self.assertEqual(len(summary["sources"]), 2)

    def test_conflicting_periode_rejects_without_creating_active_file(self):
        self.extension.write_text(self.original.read_text(encoding="utf-8").replace("4698", "4699"), encoding="utf-8")
        with self.assertRaises(ValueError):
            build_active_dataset([self.original, self.extension], self.output)
        self.assertFalse(self.output.exists())
        self.assertIn("4698", self.original.read_text(encoding="utf-8"))

    def test_source_is_never_used_as_destination(self):
        with self.assertRaises(ValueError):
            build_active_dataset([self.original, self.extension], self.original)
        self.assertIn("4698", self.original.read_text(encoding="utf-8"))

    def test_period_gap_rejects_incomplete_output(self):
        self.extension.write_text(
            "No.\tTanggal\tHari\tPasaran\tResult\n1\t18 Dec 2026\tJumat\tGWIN - 999\t0001\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            build_active_dataset([self.original, self.extension], self.output)
        self.assertFalse(self.output.exists())

    def test_project_active_file_is_default_only_after_audited_generation(self):
        self.assertTrue(ACTIVE_DATA_PATH.exists(), "Generate the audited active artifact first")
        self.assertEqual(DEFAULT_DATA_PATH, ACTIVE_DATA_PATH)
        records = load_records(ACTIVE_DATA_PATH)
        self.assertEqual(records[-1].periode, 485)
        self.assertEqual(records[-1].result, "6153")
        self.assertEqual(next(record.result for record in records if record.periode == 415), "0928")
        self.assertEqual(len({record.periode for record in records}), len(records))


if __name__ == "__main__":
    unittest.main()
