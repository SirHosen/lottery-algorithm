#!/usr/bin/env python3
"""CLI utama projek ALGORITMA ANGKA: analisis keacakan, backtest, prediksi probabilistik, dan update live."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.model import (
    ModelConfig,
    evaluate_draw,
    fit_forecast,
    run_walk_forward_backtest,
)
from src.parser import DEFAULT_DATA_PATH, add_record, load_records, validate_result
from src.randomness import run_randomness_analysis
from src.report import (
    format_backtest_report,
    format_evaluation_report,
    format_forecast_report,
    format_randomness_report,
)
from src.web import serve_dashboard


def _build_config(args: argparse.Namespace) -> ModelConfig:
    decay = getattr(args, "decay", 0.99)
    m_pos = getattr(args, "m_pos", 100.0)
    return ModelConfig(
        name=f"Hier-Pos + Structural + Recency({decay})",
        m_pos=m_pos,
        use_structural=True,
        decay=decay,
    )


def cmd_analyze(args: argparse.Namespace) -> int:
    records = load_records(Path(args.data))
    rep = run_randomness_analysis(records, mc_runs=args.mc_runs, perm_runs=args.perm_runs)
    print(format_randomness_report(rep))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    records = load_records(Path(args.data))
    summaries = run_walk_forward_backtest(records, start_index=args.start)
    print(format_backtest_report(summaries))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    records = load_records(Path(args.data))
    cfg = _build_config(args)
    fc = fit_forecast(records, config=cfg)
    print(format_forecast_report(fc, top_k=args.top))
    if args.json_out:
        payload = {
            "last_periode": fc.last_periode,
            "next_periode": fc.next_periode,
            "entropy_bits": fc.entropy_bits,
            "effective_space": fc.effective_space,
            "learned_weights": fc.learned_weights,
            "pos_ranked": [
                [{"digit": d, "prob": round(p, 6), "lift": round(lf, 4)} for d, p, lf in pos_list]
                for pos_list in fc.ranked_digits_per_pos()
            ],
            "top_2d_tail": [
                {"angka": s, "prob": round(p, 6), "lift": round(lf, 4)} for s, p, lf in fc.top_2d("tail", 20)
            ],
            "top_4d": [
                {"angka": s, "prob": round(p, 7), "lift": round(lf, 4), "tags": tags}
                for s, p, lf, tags in fc.top_4d(args.top)
            ],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON prediksi tersimpan di: {args.json_out}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    records = load_records(Path(args.data))
    cfg = _build_config(args)
    ev = evaluate_draw(records, args.result, config=cfg)
    print(format_evaluation_report(ev))
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    data_path = Path(args.data)
    records_before = load_records(data_path)
    cfg = _build_config(args)
    clean = validate_result(args.result)

    # 1. Evaluasi angka baru terhadap prediksi SEBELUM data masuk (zero leakage!)
    ev = evaluate_draw(records_before, clean, config=cfg)
    print(format_evaluation_report(ev))

    if args.dry_run:
        print("[DRY-RUN] File rekap tidak diubah.")
        return 0

    # 2. Simpan ke rekap angka.md
    new_rec = add_record(
        result=clean,
        path=data_path,
        tanggal=args.tanggal,
        hari=args.hari,
        pasaran=args.pasaran,
    )
    print(f"[TERSIMPAN] {new_rec.pasaran} ({new_rec.tanggal}, {new_rec.hari}) = {new_rec.result} -> {data_path}\n")

    # 3. Hitung ulang prediksi periode berikutnya
    records_after = load_records(data_path)
    fc = fit_forecast(records_after, config=cfg)
    print(format_forecast_report(fc, top_k=args.top))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    records = load_records(Path(args.data))
    rep = run_randomness_analysis(records, mc_runs=args.mc_runs, perm_runs=args.perm_runs)
    print(format_randomness_report(rep))
    print()
    summaries = run_walk_forward_backtest(records, start_index=args.start)
    print(format_backtest_report(summaries))
    print()
    cfg = _build_config(args)
    fc = fit_forecast(records, config=cfg)
    print(format_forecast_report(fc, top_k=args.top))
    return 0


def cmd_interactive(args: argparse.Namespace) -> int:
    data_path = Path(args.data)
    cfg = _build_config(args)
    records = load_records(data_path)
    fc = fit_forecast(records, config=cfg)
    print(format_forecast_report(fc, top_k=12))
    print("Mode Live Interaktif (jadwal setiap jam di menit :15 — 00:15, 01:15, ..., 23:15):")
    print("  - Ketik 4 digit angka baru (contoh: 6120) untuk evaluasi + simpan + update prediksi.")
    print("  - Ketik 'eval 6120' untuk evaluasi tanpa menyimpan.")
    print("  - Ketik 'analyze' atau 'backtest' untuk melihat laporan statistik terbaru.")
    print("  - Ketik 'q' / 'exit' untuk keluar.\n")

    while True:
        try:
            raw = input(f"[GWIN - {records[-1].periode + 1}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKeluar dari mode interaktif.")
            return 0
        if not raw:
            continue
        low = raw.lower()
        if low in ("q", "quit", "exit"):
            return 0
        if low == "analyze":
            rep = run_randomness_analysis(records)
            print(format_randomness_report(rep))
            continue
        if low == "backtest":
            print(format_backtest_report(run_walk_forward_backtest(records)))
            continue
        if low.startswith("eval "):
            num = raw.split(None, 1)[1].strip()
            try:
                ev = evaluate_draw(records, num, config=cfg)
                print(format_evaluation_report(ev))
            except ValueError as exc:
                print(f"Error: {exc}")
            continue

        try:
            clean = validate_result(raw)
        except ValueError as exc:
            print(f"Input tidak dikenal ({exc}). Masukkan 4 digit angka atau perintah.")
            continue

        ev = evaluate_draw(records, clean, config=cfg)
        print(format_evaluation_report(ev))
        new_rec = add_record(clean, path=data_path)
        print(f"[TERSIMPAN] {new_rec.pasaran} = {new_rec.result}\n")
        records = load_records(data_path)
        fc = fit_forecast(records, config=cfg)
        print(format_forecast_report(fc, top_k=12))


def cmd_ui(args: argparse.Namespace) -> int:
    return serve_dashboard(
        data_path=Path(args.data),
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="algoritma-angka",
        description="Analisis keacakan, backtest, dan perhitungan probabilistik data 4-digit GWIN.",
    )
    p.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Path file rekap angka.md (default: ./rekap angka.md)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Jalankan suite uji keacakan & deteksi pola")
    p_an.add_argument("--mc-runs", type=int, default=400, help="Jumlah simulasi Monte Carlo (default: 400)")
    p_an.add_argument("--perm-runs", type=int, default=400, help="Jumlah permutasi Mutual Information (default: 400)")
    p_an.set_defaults(func=cmd_analyze)

    p_bt = sub.add_parser("backtest", help="Jalankan walk-forward out-of-sample backtest")
    p_bt.add_argument("--start", type=int, default=40, help="Indeks awal evaluasi out-of-sample (default: 40)")
    p_bt.set_defaults(func=cmd_backtest)

    p_pr = sub.add_parser("predict", help="Hitung probabilitas & ranking untuk periode berikutnya")
    p_pr.add_argument("--top", type=int, default=15, help="Jumlah Top 4D ditampilkan (default: 15)")
    p_pr.add_argument("--decay", type=float, default=0.99, help="Faktor peluruhan recency (default: 0.99; 1.0=tanpa decay)")
    p_pr.add_argument("--m-pos", type=float, default=100.0, help="Kekuatan shrinkage hierarkis posisi (default: 100)")
    p_pr.add_argument("--json-out", default=None, help="Simpan ringkasan prediksi ke file JSON")
    p_pr.set_defaults(func=cmd_predict)

    p_ev = sub.add_parser("eval", help="Evaluasi 1 angka baru terhadap prediksi saat ini tanpa mengubah file rekap")
    p_ev.add_argument("result", help="Angka 4 digit yang baru keluar (contoh: 6120)")
    p_ev.add_argument("--decay", type=float, default=0.99)
    p_ev.add_argument("--m-pos", type=float, default=100.0)
    p_ev.set_defaults(func=cmd_eval)

    p_ad = sub.add_parser("add", help="Evaluasi angka baru, simpan ke rekap angka.md, lalu hitung ulang prediksi")
    p_ad.add_argument("result", help="Angka 4 digit yang baru keluar (contoh: 6120)")
    p_ad.add_argument("--tanggal", default=None, help="Tanggal manual (contoh: '18 Dec 2026')")
    p_ad.add_argument("--hari", default=None, help="Nama hari manual (contoh: 'Jumat')")
    p_ad.add_argument("--pasaran", default=None, help="Label pasaran manual (contoh: 'GWIN - 413')")
    p_ad.add_argument("--top", type=int, default=15)
    p_ad.add_argument("--decay", type=float, default=0.99)
    p_ad.add_argument("--m-pos", type=float, default=100.0)
    p_ad.add_argument("--dry-run", action="store_true", help="Evaluasi saja tanpa menulis ke rekap angka.md")
    p_ad.set_defaults(func=cmd_add)

    p_rp = sub.add_parser("report", help="Tampilkan laporan lengkap (analyze + backtest + predict)")
    p_rp.add_argument("--top", type=int, default=15)
    p_rp.add_argument("--start", type=int, default=40)
    p_rp.add_argument("--mc-runs", type=int, default=400)
    p_rp.add_argument("--perm-runs", type=int, default=400)
    p_rp.add_argument("--decay", type=float, default=0.99)
    p_rp.add_argument("--m-pos", type=float, default=100.0)
    p_rp.set_defaults(func=cmd_report)

    p_in = sub.add_parser("interactive", help="Mode interaktif untuk input angka baru tiap jam (menit :15)")
    p_in.add_argument("--decay", type=float, default=0.99)
    p_in.add_argument("--m-pos", type=float, default=100.0)
    p_in.set_defaults(func=cmd_interactive)

    p_ui = sub.add_parser("ui", help="Jalankan Web Analytics Dashboard lokal di browser")
    p_ui.add_argument("--host", default="127.0.0.1", help="Host bind server (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8765, help="Port server (default: 8765)")
    p_ui.add_argument("--no-browser", action="store_true", help="Jangan buka browser otomatis")
    p_ui.set_defaults(func=cmd_ui)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
