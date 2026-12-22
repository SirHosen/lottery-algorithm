#!/usr/bin/env python3
"""CLI utama projek ALGORITMA ANGKA v2.0 (standar Audit Edisi 2.0 + Adaptive BMA + Ledger)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.ledger import (
    lock_prediction,
    resolve_ledger_for_draw,
    resolve_ledger_for_target,
    summarize_ledger,
    verify_ledger_chain_detail,
)
from src.model import (
    ForecastResult,
    ModelConfig,
    evaluate_draw_with_forecast,
    fit_adaptive_bma,
    fit_forecast,
    run_full_backtest_suite,
)
from src.parser import ACTIVE_DATA_PATH, DEFAULT_DATA_PATH, add_record, audit_data_quality, load_records, validate_result
from src.randomness import run_randomness_analysis
from src.report import (
    format_backtest_report,
    format_evaluation_report,
    format_forecast_report,
    format_ledger_report,
    format_randomness_report,
)
from src.web import serve_dashboard


def _build_forecast(records, args: argparse.Namespace) -> tuple[ForecastResult, str]:
    mode = getattr(args, "mode", "bma")
    if mode == "bma":
        alpha_mix = getattr(args, "alpha_mix", 0.05)
        return fit_adaptive_bma(records, alpha_mix=alpha_mix), "bma"
    decay_arg = getattr(args, "decay", None)
    decay = 0.99 if decay_arg is None else decay_arg
    m_pos = getattr(args, "m_pos", 100.0)
    use_struct = not getattr(args, "no_structural", False)
    cfg = ModelConfig(
        name=f"Hier-Pos(M={m_pos}) + {'Struct' if use_struct else 'NoStruct'} + Decay({decay})",
        m_pos=m_pos,
        use_structural=use_struct,
        decay=decay,
    )
    return fit_forecast(records, config=cfg), "manual"


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode",
        choices=("bma", "manual"),
        default="bma",
        help="Mode model: 'bma' (Adaptive Fixed-Share, default) atau 'manual'",
    )
    parser.add_argument("--alpha-mix", type=float, default=0.05, help="Mixing rate Fixed-Share BMA (default: 0.05)")
    parser.add_argument("--decay", type=float, default=None, help="Faktor peluruhan (default: 0.99 mode manual, 1.00 mode --research-data)")
    parser.add_argument("--m-pos", type=float, default=100.0, help="Shrinkage hierarkis posisi mode manual (default: 100)")
    parser.add_argument("--no-structural", action="store_true", help="Nonaktifkan layer pola ABAB/AABB/AS==KOP pada mode manual")


def cmd_analyze(args: argparse.Namespace) -> int:
    data_path = Path(args.data)
    records = load_records(data_path)
    dq = audit_data_quality(data_path)
    rep = run_randomness_analysis(records, mc_runs=args.mc_runs, perm_runs=args.perm_runs)
    print(format_randomness_report(rep, data_quality=dq))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Laporan audit lengkap Edisi 2.0 (kualitas data + SHA-256 + uji berganda + daya + BF01 + backtest)."""
    data_path = Path(args.data)
    records = load_records(data_path)
    dq = audit_data_quality(data_path)
    rep = run_randomness_analysis(records, mc_runs=args.mc_runs, perm_runs=args.perm_runs)
    print(format_randomness_report(rep, data_quality=dq))
    print()
    full_bt = run_full_backtest_suite(records, start_index=args.start, alpha_mix=args.alpha_mix)
    print(format_backtest_report(full_bt.models, full=full_bt))
    if args.json_out:
        out_payload = {
            "data_quality": dq,
            "verdict_is_uniform": rep.verdict_is_uniform,
            "verdict_is_deterministic": rep.verdict_is_deterministic,
            "bayes_factor": rep.bayes_factor,
            "power_analysis": rep.power_analysis,
            "modulo_bias_check": rep.modulo_bias_check,
            "multiple_testing": [vars(e) for e in rep.multiple_testing_table],
            "backtest_models": [vars(m) for m in full_bt.models],
            "strategy_benchmarks_2d": full_bt.strategy_benchmarks_2d,
            "bma_current_weights": full_bt.bma_current_weights,
        }
        Path(args.json_out).write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON audit tersimpan di: {args.json_out}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    records = load_records(Path(args.data))
    full_bt = run_full_backtest_suite(records, start_index=args.start, alpha_mix=args.alpha_mix)
    print(format_backtest_report(full_bt.models, full=full_bt))
    return 0


def _cmd_research_predict(args: argparse.Namespace) -> int:
    """Run the same program on an Appendix-B 2D/3D/4D CSV dataset."""
    from dataclasses import replace

    from src.integrated import AuditPlan, ResearchPipeline, load_research_csv

    if args.lock:
        raise ValueError("--lock saat ini khusus ledger GWIN/native 4D; CSV terpadu tidak boleh dipaksakan ke periode GWIN.")
    records = load_research_csv(Path(args.research_data))
    plan = AuditPlan.for_format(
        records[0].format_k,
        exploration_size=args.exploration_size,
        mc_runs=args.mc_runs,
    )
    plan = replace(plan, seed=args.seed)
    if args.save_plan:
        plan.save(Path(args.save_plan))
        print(f"[PLAN] Pra-registrasi disimpan (eksklusif): {args.save_plan} (hash={plan.plan_hash()[:16]}...)")
    research_decay = 1.0 if args.decay is None else args.decay
    result = ResearchPipeline(records, plan=plan, decay=research_decay).run()
    print("=" * 78)
    print(f"  PREDIKSI TERPADU EDISI 2.0 | format={records[0].format_k}D | n={len(records)} | rules={records[0].rules_version}")
    print("  Semua format turunan adalah marginal eksak dari satu distribusi gabungan.")
    for k, forecast in sorted(result["forecast"].items(), reverse=True):
        print(f"\n[{k}D] {forecast.model_name} | baseline top-{args.top}={forecast.baseline_top_k(args.top):.6%}")
        print("  " + ", ".join(f"{text} ({forecast.probability(text):.6g})" for text in forecast.top_strings(args.top)))
    print(f"\nMultiplicity: m={result['audit']['family_m']} | walk-forward n={result['backtest'].get('trials', 0)} | plan={plan.plan_hash()[:16]}...")
    print("Peringatan: hasil riwayat bukan jaminan prediksi; model dapat kalah dari tebakan seragam pada undian adil.")
    if args.json_out:
        payload = {
            "forecasts": {
                str(k): {
                    "model_name": forecast.model_name,
                    "n_space": forecast.n_space,
                    "top": [{"result": text, "prob": forecast.probability(text)} for text in forecast.top_strings(args.top)],
                    "baseline_top_k": forecast.baseline_top_k(args.top),
                }
                for k, forecast in result["forecast"].items()
            },
            "audit": result["audit"],
            "backtest": result["backtest"],
            "report": result["report"],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON penelitian tersimpan di: {args.json_out}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    if getattr(args, "research_data", None):
        return _cmd_research_predict(args)

    data_path = Path(args.data)
    records = load_records(data_path)
    fc, mode = _build_forecast(records, args)
    print(format_forecast_report(fc, top_k=args.top))
    if args.lock:
        entry = lock_prediction(fc, data_path=data_path, ledger_path=_ledger_for_data(data_path), model_mode=mode, expert_weights=fc.expert_weights)
        print(f"[LEDGER] Prediksi {entry['target_pasaran']} dikunci: id={entry['id']} (SHA-256={entry['data_sha256'][:16]}...)")
    if args.json_out:
        payload = {
            "model_mode": mode,
            "model_name": fc.config.name,
            "last_periode": fc.last_periode,
            "next_periode": fc.next_periode,
            "entropy_bits": fc.entropy_bits,
            "effective_space": fc.effective_space,
            "expert_weights": fc.expert_weights,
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
    fc, _ = _build_forecast(records, args)
    ev = evaluate_draw_with_forecast(records, fc, args.result)
    print(format_evaluation_report(ev))
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    data_path = Path(args.data)
    records_before = load_records(data_path)
    clean = validate_result(args.result)

    # 1. Evaluasi angka baru terhadap prediksi SEBELUM data masuk (zero leakage!)
    fc_before, _ = _build_forecast(records_before, args)
    ev = evaluate_draw_with_forecast(records_before, fc_before, clean)
    print(format_evaluation_report(ev))

    if args.dry_run:
        print("[DRY-RUN] File rekap tidak diubah.")
        return 0

    # 2. Pre-flight integritas ledger agar tidak terjadi split-brain saat simpan
    ledger_path = _ledger_for_data(data_path)
    chain = verify_ledger_chain_detail(ledger_path)
    if chain["exists"] and not chain["valid"]:
        raise ValueError(
            f"Penyimpanan dibatalkan agar dataset & ledger tidak split-brain; ledger korup: {chain['error']}"
        )
    new_rec = add_record(
        result=clean,
        path=data_path,
        tanggal=args.tanggal,
        hari=args.hari,
        pasaran=args.pasaran,
        expected_periode=fc_before.next_periode,
    )
    try:
        resolved = resolve_ledger_for_draw(ev, ledger_path=ledger_path)
    except (OSError, ValueError, TimeoutError) as exc:
        resolved = 0
        print(f"[PERINGATAN LEDGER] Data sudah tersimpan, tetapi resolusi ledger gagal: {exc}")
        print(f"  Coba ulang dengan: python3 main.py ledger --resolve {new_rec.periode} {new_rec.result}")
    print(f"[TERSIMPAN] {new_rec.pasaran} ({new_rec.tanggal}, {new_rec.hari}) = {new_rec.result} -> {data_path}")
    if resolved:
        print(f"[LEDGER] {resolved} prediksi pre-draw diselesaikan otomatis untuk {new_rec.pasaran}.")
    print()

    # 3. Hitung ulang prediksi periode berikutnya
    records_after = load_records(data_path)
    fc_after, _ = _build_forecast(records_after, args)
    print(format_forecast_report(fc_after, top_k=args.top))
    return 0


def _ledger_for_data(data_path: Path) -> Path:
    from src.ledger import DEFAULT_LEDGER_PATH
    return DEFAULT_LEDGER_PATH if data_path.resolve() == DEFAULT_DATA_PATH.resolve() else data_path.parent / "prediction_ledger.jsonl"


def cmd_ledger(args: argparse.Namespace) -> int:
    ledger_path = _ledger_for_data(Path(args.data))
    if args.resolve:
        target_p_raw, actual_res = args.resolve
        target_p = int(target_p_raw)
        resolved = resolve_ledger_for_target(target_p, actual_res, ledger_path=ledger_path)
        print(f"[LEDGER] {resolved} prediksi pending diselesaikan untuk GWIN - {target_p} ({validate_result(actual_res)}).")
        return 0
    if args.verify:
        detail = verify_ledger_chain_detail(ledger_path)
        status = "VALID" if detail["valid"] else "TIDAK VALID"
        state = "tersedia" if detail["exists"] else "belum dibuat"
        print(f"[LEDGER CHAIN] {status} | file={ledger_path} ({state}) | events={detail['events']}")
        if detail["error"]:
            print(f"  Error: {detail['error']}")
        return 0 if detail["valid"] else 1
    print(format_ledger_report(summarize_ledger(ledger_path)))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data_path = Path(args.data)
    records = load_records(data_path)
    dq = audit_data_quality(data_path)
    rep = run_randomness_analysis(records, mc_runs=args.mc_runs, perm_runs=args.perm_runs)
    print(format_randomness_report(rep, data_quality=dq))
    print()
    full_bt = run_full_backtest_suite(records, start_index=args.start, alpha_mix=args.alpha_mix)
    print(format_backtest_report(full_bt.models, full=full_bt))
    print()
    fc, _ = _build_forecast(records, args)
    print(format_forecast_report(fc, top_k=args.top))
    return 0


def cmd_interactive(args: argparse.Namespace) -> int:
    data_path = Path(args.data)
    records = load_records(data_path)
    fc, mode = _build_forecast(records, args)
    print(format_forecast_report(fc, top_k=12))
    print("Mode Live Interaktif (jadwal setiap jam di menit :15 — 00:15, 01:15, ..., 23:15):")
    print("  - Ketik 4 digit angka baru (contoh: 6120) untuk evaluasi + simpan + update prediksi.")
    print("  - Ketik 'eval 6120' untuk evaluasi tanpa menyimpan.")
    print("  - Ketik 'lock' untuk mengunci prediksi saat ini ke prediction_ledger.jsonl.")
    print("  - Ketik 'analyze' / 'backtest' / 'ledger' untuk laporan.")
    print("  - Ketik 'q' / 'exit' untuk keluar.\n")

    while True:
        try:
            raw = input(f"[GWIN - {records[-1].periode + 1} | {mode.upper()}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKeluar dari mode interaktif.")
            return 0
        if not raw:
            continue
        low = raw.lower()
        if low in ("q", "quit", "exit"):
            return 0
        if low == "analyze":
            print(format_randomness_report(run_randomness_analysis(records), data_quality=audit_data_quality(data_path)))
            continue
        if low == "backtest":
            fb = run_full_backtest_suite(records)
            print(format_backtest_report(fb.models, full=fb))
            continue
        if low == "ledger":
            print(format_ledger_report(summarize_ledger(_ledger_for_data(data_path))))
            continue
        if low == "lock":
            entry = lock_prediction(fc, data_path=data_path, ledger_path=_ledger_for_data(data_path), model_mode=mode, expert_weights=fc.expert_weights)
            print(f"[LEDGER] Terkunci: {entry['target_pasaran']} (id={entry['id']})")
            continue
        if low.startswith("eval "):
            num = raw.split(None, 1)[1].strip()
            try:
                ev = evaluate_draw_with_forecast(records, fc, num)
                print(format_evaluation_report(ev))
            except ValueError as exc:
                print(f"Error: {exc}")
            continue

        try:
            clean = validate_result(raw)
        except ValueError as exc:
            print(f"Input tidak dikenal ({exc}). Masukkan 4 digit angka atau perintah.")
            continue

        ev = evaluate_draw_with_forecast(records, fc, clean)
        print(format_evaluation_report(ev))
        ledger_path = _ledger_for_data(data_path)
        chain = verify_ledger_chain_detail(ledger_path)
        if chain["exists"] and not chain["valid"]:
            print(f"[ERROR] Penyimpanan dibatalkan karena ledger korup: {chain['error']}")
            continue
        new_rec = add_record(clean, path=data_path, expected_periode=fc.next_periode)
        try:
            resolve_ledger_for_draw(ev, ledger_path=ledger_path)
        except (OSError, ValueError, TimeoutError) as exc:
            print(f"[PERINGATAN LEDGER] Data tersimpan, namun resolusi ledger gagal: {exc}")
            print(f"  Coba ulang: python3 main.py ledger --resolve {new_rec.periode} {new_rec.result}")
        print(f"[TERSIMPAN] {new_rec.pasaran} = {new_rec.result}\n")
        records = load_records(data_path)
        fc, mode = _build_forecast(records, args)
        print(format_forecast_report(fc, top_k=12))


def cmd_merge_data(args: argparse.Namespace) -> int:
    from src.data_merge import build_active_dataset

    summary = build_active_dataset([Path(value) for value in args.sources], Path(args.output))
    print("AUDIT & MERGE SELESAI — sumber TIDAK dimodifikasi")
    for source in summary["sources"]:
        print(
            f"  {source['path']}: n={source['n_records']}, range={source['period_range']}, "
            f"SHA256={source['sha256']}"
        )
    print(
        f"AKTIF: {summary['destination']} | n={summary['n_records']} | "
        f"GWIN {summary['range'][0]}..{summary['range'][1]} | SHA256={summary['sha256']}"
    )
    print("Sumber tetap identik secara SHA-256. Prediksi native berikutnya memakai file aktif ini secara default.")
    return 0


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
        description="Analisis keacakan standar Edisi 2.0, Adaptive BMA, backtest, dan prediksi probabilistik GWIN 4D.",
    )
    p.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Path file rekap aktif (default: ./rekap angka aktif.md)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_merge = sub.add_parser("merge-data", help="Audit dua+ rekap native, bentuk file aktif tanpa mengubah sumber")
    p_merge.add_argument("sources", nargs="+", help="File sumber rekap native, contoh: 'rekap angka.md' 'rekap angka 2.md'")
    p_merge.add_argument("-o", "--output", default=str(ACTIVE_DATA_PATH), help="File aktif baru (default: rekap angka aktif.md)")
    p_merge.set_defaults(func=cmd_merge_data)

    p_an = sub.add_parser("analyze", help="Jalankan suite uji keacakan Edisi 2.0")
    p_an.add_argument("--mc-runs", type=int, default=400, help="Jumlah simulasi Monte Carlo (default: 400)")
    p_an.add_argument("--perm-runs", type=int, default=400, help="Jumlah permutasi Mutual Information (default: 400)")
    p_an.set_defaults(func=cmd_analyze)

    p_au = sub.add_parser("audit", help="Jalankan laporan audit penuh (data quality + uji berganda + daya + BF01 + backtest)")
    p_au.add_argument("--mc-runs", type=int, default=400)
    p_au.add_argument("--perm-runs", type=int, default=400)
    p_au.add_argument("--start", type=int, default=40)
    p_au.add_argument("--alpha-mix", type=float, default=0.05)
    p_au.add_argument("--json-out", default=None, help="Simpan ringkasan audit ke JSON")
    p_au.set_defaults(func=cmd_audit)

    p_bt = sub.add_parser("backtest", help="Jalankan walk-forward out-of-sample backtest & benchmark strategi")
    p_bt.add_argument("--start", type=int, default=40, help="Indeks awal evaluasi out-of-sample (default: 40)")
    p_bt.add_argument("--alpha-mix", type=float, default=0.05)
    p_bt.set_defaults(func=cmd_backtest)

    p_pr = sub.add_parser("predict", help="Hitung probabilitas & ranking untuk periode berikutnya")
    p_pr.add_argument("--top", type=int, default=15, help="Jumlah Top 4D ditampilkan (default: 15)")
    p_pr.add_argument("--lock", action="store_true", help="Kunci prediksi ini di prediction_ledger.jsonl sebelum hasil keluar")
    p_pr.add_argument("--research-data", default=None, help="CSV Lampiran B (2D/3D/4D) untuk pipeline metadata/audit terpadu")
    p_pr.add_argument("--exploration-size", type=int, default=0, help="Jumlah awal data eksplorasi pada manifest penelitian (default: 0)")
    p_pr.add_argument("--mc-runs", type=int, default=10000, help="Jumlah simulasi Monte Carlo untuk --research-data (default: 10000)")
    p_pr.add_argument("--seed", type=int, default=20261220, help="Seed RNG deterministik untuk --research-data (default: 20261220)")
    p_pr.add_argument("--save-plan", default=None, help="Simpan manifest AuditPlan eksklusif (JSON) sebelum analisis --research-data")
    p_pr.add_argument("--json-out", default=None, help="Simpan ringkasan prediksi ke file JSON")
    _add_model_args(p_pr)
    p_pr.set_defaults(func=cmd_predict)

    p_ev = sub.add_parser("eval", help="Evaluasi 1 angka baru tanpa mengubah file rekap")
    p_ev.add_argument("result", help="Angka 4 digit yang baru keluar (contoh: 6120)")
    _add_model_args(p_ev)
    p_ev.set_defaults(func=cmd_eval)

    p_ad = sub.add_parser("add", help="Evaluasi angka baru, simpan ke rekap aktif, resolve ledger, lalu hitung next")
    p_ad.add_argument("result", help="Angka 4 digit yang baru keluar (contoh: 6120)")
    p_ad.add_argument("--tanggal", default=None, help="Tanggal manual (contoh: '18 Dec 2026')")
    p_ad.add_argument("--hari", default=None, help="Nama hari manual (contoh: 'Jumat')")
    p_ad.add_argument("--pasaran", default=None, help="Label pasaran manual (contoh: 'GWIN - 415')")
    p_ad.add_argument("--top", type=int, default=15)
    p_ad.add_argument("--dry-run", action="store_true", help="Evaluasi saja tanpa menulis ke file rekap")
    _add_model_args(p_ad)
    p_ad.set_defaults(func=cmd_add)

    p_ld = sub.add_parser("ledger", help="Tampilkan pre-draw prediction ledger, verifikasi rantai hash, atau retry resolve")
    p_ld.add_argument("--verify", action="store_true", help="Verifikasi integritas JSON dan rantai hash ledger tanpa menulis file")
    p_ld.add_argument("--resolve", nargs=2, metavar=("PERIODE", "RESULT"), default=None, help="Coba ulang resolusi pending lock untuk PERIODE & RESULT")
    p_ld.set_defaults(func=cmd_ledger)

    p_rp = sub.add_parser("report", help="Tampilkan laporan lengkap (analyze + backtest + predict)")
    p_rp.add_argument("--top", type=int, default=15)
    p_rp.add_argument("--start", type=int, default=40)
    p_rp.add_argument("--mc-runs", type=int, default=400)
    p_rp.add_argument("--perm-runs", type=int, default=400)
    _add_model_args(p_rp)
    p_rp.set_defaults(func=cmd_report)

    p_in = sub.add_parser("interactive", help="Mode interaktif untuk input angka baru tiap jam (menit :15)")
    _add_model_args(p_in)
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
