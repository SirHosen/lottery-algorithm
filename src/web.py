"""Server web lokal (pure Python stdlib) & JSON REST API untuk UI Dashboard ALGORITMA ANGKA."""

from __future__ import annotations

import json
import math
import mimetypes
import threading
import urllib.parse
import webbrowser
from collections import Counter, defaultdict
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .model import (
    UNIFORM_BITS_4D,
    ModelConfig,
    evaluate_draw,
    fit_forecast,
    run_walk_forward_backtest,
)
from .parser import DEFAULT_DATA_PATH, DrawRecord, add_record, load_records, validate_result
from .randomness import POSITION_NAMES, run_randomness_analysis
from .stats_math import chi2_contingency, chi2_goodness_of_fit, classify_pattern

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_JSON_BODY_BYTES = 65536


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _anchor_hour_for_periode(records: list[DrawRecord]) -> int:
    """Tentukan residu (periode % 24) yang berkorespondensi dengan jam 00:15 secara stabil.

    Mengambil modus (periode_awal_hari % 24) dari seluruh hari penuh (24 keluaran) terbaru,
    sehingga 1 input terlambat lewat tengah malam tidak menggeser seluruh jadwal jam.
    """
    if not records:
        return 0
    by_day: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_day[r.tanggal].append(r.periode)

    # Prioritaskan hari-hari penuh (24 keluaran) yang paling konsisten
    full_day_starts = [min(ps) % 24 for ps in by_day.values() if len(ps) == 24]
    if full_day_starts:
        # Jika ada tie, pilih residu dari hari penuh terbaru (urut belakang -> depan)
        counts = Counter(full_day_starts)
        max_freq = max(counts.values())
        for mod_val in reversed(full_day_starts):
            if counts[mod_val] == max_freq:
                return mod_val

    latest_date = records[-1].tanggal
    return min(by_day[latest_date]) % 24


def _compute_shift_stats(records: list[DrawRecord], anchor_periode: int) -> dict[str, Any]:
    """Analisis distribusi digit & pola berdasarkan 4 shift jam (00:15..23:15)."""
    shift_defs = [
        ("Dini Hari", "00:15–05:15", range(0, 6)),
        ("Pagi", "06:15–11:15", range(6, 12)),
        ("Siang / Sore", "12:15–17:15", range(12, 18)),
        ("Malam", "18:15–23:15", range(18, 24)),
    ]
    shifts_out: list[dict[str, Any]] = []
    table: list[list[int]] = []
    for name, window, hrs in shift_defs:
        sub = [r for r in records if ((r.periode - anchor_periode) % 24) in hrs]
        ds = [d for r in sub for d in r.digits]
        c = Counter(ds)
        counts = [c[d] for d in range(10)]
        table.append(counts)
        chi2, _, pv = chi2_goodness_of_fit(counts) if ds else (0.0, 9, 1.0)
        tot = len(ds) or 1
        n_sub = len(sub) or 1
        shifts_out.append(
            {
                "name": name,
                "window": window,
                "n": len(sub),
                "counts": counts,
                "chi2": round(chi2, 2),
                "p_value": pv,
                "share_012": round(sum(c[d] for d in (0, 1, 2)) / tot, 4),
                "share_345": round(sum(c[d] for d in (3, 4, 5)) / tot, 4),
                "p01_rate": round(sum(1 for r in sub if r.digits[0] == r.digits[1]) / n_sub, 4),
                "abab_count": sum(1 for r in sub if r.digits[0] == r.digits[2] and r.digits[1] == r.digits[3]),
            }
        )
    hom_chi2, hom_df, hom_p = chi2_contingency(table)
    return {
        "shifts": shifts_out,
        "homogeneity_chi2": round(hom_chi2, 2),
        "homogeneity_df": hom_df,
        "homogeneity_p": hom_p,
    }


def _compute_regime_blocks(records: list[DrawRecord], block_size: int = 20) -> dict[str, Any]:
    """Hitung tren per blok periode (deteksi regime shift) & perbandingan 10 draw terakhir."""
    blocks: list[dict[str, Any]] = []
    for start in range(0, len(records), block_size):
        chunk = records[start : start + block_size]
        ds = [d for r in chunk for d in r.digits]
        c = Counter(ds)
        counts = [c[d] for d in range(10)]
        chi2, _, p_val = chi2_goodness_of_fit(counts)
        tot = len(ds)
        s012 = sum(c[d] for d in (0, 1, 2)) / tot if tot else 0.0
        s345 = sum(c[d] for d in (3, 4, 5)) / tot if tot else 0.0
        p01 = sum(1 for r in chunk if r.digits[0] == r.digits[1]) / len(chunk)
        abab = sum(1 for r in chunk if r.digits[0] == r.digits[2] and r.digits[1] == r.digits[3])
        blocks.append(
            {
                "label": f"P{chunk[0].periode}-{chunk[-1].periode}",
                "start_periode": chunk[0].periode,
                "end_periode": chunk[-1].periode,
                "n": len(chunk),
                "counts": counts,
                "chi2": round(chi2, 2),
                "p_value": p_val,
                "share_012": round(s012, 4),
                "share_345": round(s345, 4),
                "p01_rate": round(p01, 4),
                "abab_count": abab,
            }
        )

    # Ringkasan 10 draw terakhir vs keseluruhan
    recent = records[-10:] if len(records) >= 10 else records
    r_ds = [d for r in recent for d in r.digits]
    r_cnt = Counter(r_ds)
    all_ds = [d for r in records for d in r.digits]
    all_cnt = Counter(all_ds)
    recent_counts = [r_cnt[d] for d in range(10)]
    r_chi2, _, r_p = chi2_goodness_of_fit(recent_counts)

    recent_vs_all = []
    for d in range(10):
        rec_pct = (r_cnt[d] / len(r_ds)) if r_ds else 0.0
        all_pct = (all_cnt[d] / len(all_ds)) if all_ds else 0.0
        recent_vs_all.append(
            {
                "digit": d,
                "recent_count": r_cnt[d],
                "recent_pct": round(rec_pct, 4),
                "all_pct": round(all_pct, 4),
                "diff_pct": round(rec_pct - all_pct, 4),
            }
        )

    # Indikator regime shift sederhana: jika blok terakhir (atau 10 draw terakhir) tidak lagi didominasi {0,1,2}
    recent_012 = sum(r_cnt[d] for d in (0, 1, 2)) / len(r_ds) if r_ds else 0.3
    all_012 = sum(all_cnt[d] for d in (0, 1, 2)) / len(all_ds) if all_ds else 0.3
    drift_alert = (all_012 - recent_012) >= 0.08 or r_p > 0.35

    return {
        "blocks": blocks,
        "recent_window": len(recent),
        "recent_range": f"GWIN - {recent[0].periode} s/d GWIN - {recent[-1].periode}",
        "recent_chi2": round(r_chi2, 2),
        "recent_p": r_p,
        "recent_012": round(recent_012, 4),
        "all_012": round(all_012, 4),
        "recent_vs_all": recent_vs_all,
        "drift_alert": drift_alert,
    }


def _parse_model_params(query: dict[str, list[str]], body: dict[str, Any] | None = None) -> ModelConfig:
    def _get(key: str, default: str) -> str:
        if body is not None and key in body and body[key] is not None:
            return str(body[key])
        vals = query.get(key)
        return vals[0] if vals else default

    decay_raw = float(_get("decay", "0.99"))
    if not math.isfinite(decay_raw):
        raise ValueError("Parameter decay harus berupa angka berhingga (0.80 - 1.00).")
    decay = max(0.80, min(1.0, decay_raw))

    m_pos_raw = _get("m_pos", "100")
    if m_pos_raw.lower() in ("none", "pooled", "inf"):
        m_pos: float | None = None
    else:
        m_pos_val = float(m_pos_raw)
        if not math.isfinite(m_pos_val):
            raise ValueError("Parameter m_pos harus berupa angka berhingga atau 'pooled'.")
        m_pos = max(1.0, min(1000.0, m_pos_val))

    use_struct = _get("structural", "true").lower() not in ("false", "0", "no")
    label = f"Hier-Pos(M={m_pos if m_pos is not None else 'Pooled'}) + {'Struct' if use_struct else 'NoStruct'} + Decay({decay:.2f})"
    return ModelConfig(name=label, m_pos=m_pos, use_structural=use_struct, decay=decay)


class DashboardState:
    """Mengelola akses data & caching aman-thread untuk server dashboard."""

    def __init__(self, data_path: Path = DEFAULT_DATA_PATH) -> None:
        self.data_path = data_path
        self._lock = threading.RLock()
        self._randomness_cache: tuple[tuple[int, int, int, int], dict[str, Any]] | None = None
        self._backtest_cache: dict[tuple[int, int, int, int, int], list[dict[str, Any]]] = {}

    def _file_key(self, records: list[DrawRecord]) -> tuple[int, int, int, int]:
        if self.data_path.exists():
            st = self.data_path.stat()
            mtime_ns, size = st.st_mtime_ns, st.st_size
        else:
            mtime_ns, size = 0, 0
        last_p = records[-1].periode if records else 0
        return (len(records), last_p, mtime_ns, size)

    def get_records(self) -> list[DrawRecord]:
        with self._lock:
            return load_records(self.data_path)

    def get_randomness_payload(self, records: list[DrawRecord]) -> dict[str, Any]:
        with self._lock:
            key = self._file_key(records)
            if self._randomness_cache and self._randomness_cache[0] == key:
                return self._randomness_cache[1]

            rep = run_randomness_analysis(records, mc_runs=400, perm_runs=300, seed=42)
            payload = {
                "n_records": rep.n_records,
                "period_gaps": rep.period_gaps,
                "draws_per_day": [
                    {
                        "tanggal": tgl,
                        "hari": hari,
                        "n": cnt,
                        "share_012": round(s012, 4),
                        "share_345": round(s345, 4),
                        "p01": p01,
                        "abab": abab,
                    }
                    for tgl, hari, cnt, s012, s345, p01, abab in rep.draws_per_day
                ],
                "global_digit_counts": rep.global_digit_counts,
                "global_chi2": round(rep.global_chi2, 3),
                "global_p": rep.global_p,
                "pos_names": list(POSITION_NAMES),
                "pos_digit_counts": rep.pos_digit_counts,
                "pos_chi2_p": [{"chi2": round(c2, 2), "p_value": pv} for c2, pv in rep.pos_chi2_p],
                "homogeneity_chi2": round(rep.homogeneity_chi2, 2),
                "homogeneity_df": rep.homogeneity_df,
                "homogeneity_p": rep.homogeneity_p,
                "val_stats": {
                    "min": f"{rep.val_min:04d}",
                    "max": f"{rep.val_max:04d}",
                    "mean": round(rep.val_mean, 1),
                    "std": round(rep.val_std, 1),
                    "z": round(rep.val_mean_z, 3),
                    "p": rep.val_mean_p,
                    "sum_digits_mean": round(rep.sum_digits_mean, 2),
                },
                "exact_duplicates": [{"result": k, "periods": ps} for k, ps in rep.exact_duplicates],
                "duplicate_pairs": rep.duplicate_pairs,
                "expected_duplicate_pairs": round(rep.expected_duplicate_pairs, 2),
                "hamming_le1_pairs": rep.hamming_le1_pairs,
                "expected_hamming_le1": round(rep.expected_hamming_le1, 1),
                "structural_patterns": [asdict(st) for st in rep.structural_patterns],
                "monte_carlo_control": rep.monte_carlo_control,
                "bigram_chi2": round(rep.bigram_chi2, 2),
                "bigram_p": rep.bigram_p,
                "top_bigrams": [{"pair": k, "count": v} for k, v in rep.top_bigrams],
                "bottom_bigrams": [{"pair": k, "count": v} for k, v in rep.bottom_bigrams],
                "two_d_stats": {
                    lbl: {
                        "unique": info["unique"],
                        "expected_unique": round(float(info["expected_unique"]), 1),
                        "chi2": round(float(info["chi2"]), 2),
                        "p_value": info["p_value"],
                        "top": [{"pair": k, "count": v} for k, v in info["top"]],  # type: ignore[union-attr]
                    }
                    for lbl, info in rep.two_d_stats.items()
                },
                "autocorr_lags": [{"lag": l, "r": round(r, 4)} for l, r in rep.autocorr_lags],
                "significant_autocorr_lags": [{"lag": l, "r": round(r, 4)} for l, r in rep.significant_autocorr_lags],
                "mi_permutation_sig": {
                    str(lag): [{"pair": name, "mi": round(mi, 4), "p_value": round(pv, 4)} for name, mi, pv in pairs]
                    for lag, pairs in rep.mi_permutation_sig.items()
                },
                "within_draw_mi": [
                    {"pair": name, "mi": round(mi, 4), "p_value": round(pv, 4)}
                    for name, mi, pv in rep.within_draw_mi
                ],
                "lcg_candidates": rep.lcg_candidates,
                "best_linear_digit_rules": [
                    {"rate": round(r, 4), "hits": h, "total": t, "rule": rule}
                    for r, h, t, rule in rep.best_linear_digit_rules
                ],
                "verdict_is_uniform": rep.verdict_is_uniform,
                "verdict_is_deterministic": rep.verdict_is_deterministic,
                "verdict_summary": rep.verdict_summary,
                "regime": _compute_regime_blocks(records, block_size=20),
                "shift_stats": _compute_shift_stats(records, _anchor_hour_for_periode(records)),
            }
            self._randomness_cache = (key, payload)
            return payload

    def get_overview(self, cfg: ModelConfig, top_k: int = 50) -> dict[str, Any]:
        records = self.get_records()
        fc = fit_forecast(records, config=cfg)
        rand_payload = self.get_randomness_payload(records)

        # Riwayat (newest-first) + tag pola + duplikat flag + estimasi jam (HH:15)
        anchor_p = _anchor_hour_for_periode(records)
        res_counts = Counter(r.result for r in records)
        history = []
        for idx, rec in enumerate(reversed(records), start=1):
            slot_h = (rec.periode - anchor_p) % 24
            history.append(
                {
                    "no": idx,
                    "tanggal": rec.tanggal,
                    "hari": rec.hari,
                    "jam": f"{slot_h:02d}:15",
                    "pasaran": rec.pasaran,
                    "periode": rec.periode,
                    "result": rec.result,
                    "tags": classify_pattern(rec.digits),
                    "is_duplicate": res_counts[rec.result] > 1,
                    "repeat_count": res_counts[rec.result],
                }
            )

        # Matrix 10x10 2D Tail (KEPALA x EKOR)
        tail_matrix = [
            [round(fc.tail_2d_probs[a * 10 + b], 6) for b in range(10)]
            for a in range(10)
        ]

        # Top 4D untuk 3 kategori
        def _pack_4d(items: list[tuple[str, float, float, list[str]]]) -> list[dict[str, Any]]:
            return [
                {
                    "rank": i,
                    "angka": num,
                    "prob": pr,
                    "lift": round(lf, 2),
                    "tags": tags,
                    "seen_before": res_counts[num] > 0,
                }
                for i, (num, pr, lf, tags) in enumerate(items, start=1)
            ]

        top_all = fc.top_4d(top_k)
        top_abcd = fc.top_4d(min(top_k, 40), predicate=lambda a, b, c, d: len({a, b, c, d}) == 4)
        top_special = fc.top_4d(
            min(top_k, 40),
            predicate=lambda a, b, c, d: (a == c and b == d) or (a == b and c == d) or (a == b),
        )

        # Hitung probabilitas per angka top-1 untuk transparansi
        top1_prob = top_all[0][1] if top_all else 0.0001
        last_slot_h = (records[-1].periode - anchor_p) % 24
        next_slot_h = (fc.next_periode - anchor_p) % 24

        return {
            "meta": {
                "n_records": len(records),
                "first_pasaran": records[0].pasaran,
                "first_tanggal": records[0].tanggal,
                "last_pasaran": records[-1].pasaran,
                "last_tanggal": records[-1].tanggal,
                "last_hari": records[-1].hari,
                "last_jam": f"{last_slot_h:02d}:15",
                "last_result": records[-1].result,
                "last_periode": records[-1].periode,
                "next_periode": fc.next_periode,
                "next_pasaran": f"GWIN - {fc.next_periode}",
                "next_jam": f"{next_slot_h:02d}:15",
                "schedule_label": "Setiap jam di menit :15 (00:15 – 23:15)",
                "uniform_bits": round(UNIFORM_BITS_4D, 4),
            },
            "config": {
                "name": cfg.name,
                "decay": cfg.decay,
                "m_pos": cfg.m_pos,
                "use_structural": cfg.use_structural,
            },
            "forecast": {
                "effective_n": round(fc.effective_n, 1),
                "entropy_bits": round(fc.entropy_bits, 4),
                "effective_space": round(fc.effective_space, 1),
                "gain_bits_vs_uniform": round(fc.gain_bits_vs_uniform, 4),
                "top1_prob": top1_prob,
                "top1_lift": round(top1_prob / 0.0001, 2),
                "learned_weights": fc.learned_weights,
                "global_probs": [round(p, 6) for p in fc.global_probs],
                "pos_probs": [[round(p, 6) for p in row] for row in fc.pos_probs],
                "pos_ranked": [
                    [
                        {"digit": d, "prob": round(p, 6), "lift": round(lf, 3)}
                        for d, p, lf in pos_list
                    ]
                    for pos_list in fc.ranked_digits_per_pos()
                ],
                "top_2d_tail": [
                    {"angka": s, "prob": round(p, 6), "lift": round(lf, 2)}
                    for s, p, lf in fc.top_2d("tail", 24)
                ],
                "top_2d_head": [
                    {"angka": s, "prob": round(p, 6), "lift": round(lf, 2)}
                    for s, p, lf in fc.top_2d("head", 24)
                ],
                "tail_2d_matrix": tail_matrix,
                "top_4d_all": _pack_4d(top_all),
                "top_4d_abcd": _pack_4d(top_abcd),
                "top_4d_special": _pack_4d(top_special),
            },
            "randomness": rand_payload,
            "history": history,
        }

    def get_backtest(self, start_index: int = 40) -> dict[str, Any]:
        with self._lock:
            records = load_records(self.data_path)
            fkey = self._file_key(records)
            ckey = (fkey[0], fkey[1], fkey[2], fkey[3], start_index)
            if ckey not in self._backtest_cache:
                summaries = run_walk_forward_backtest(records, start_index=start_index)
                self._backtest_cache[ckey] = [asdict(s) for s in summaries]
            return {
                "n_records": len(records),
                "start_index": start_index,
                "models": self._backtest_cache[ckey],
            }

    def eval_number(self, result: str, cfg: ModelConfig) -> dict[str, Any]:
        records = self.get_records()
        ev = evaluate_draw(records, result, config=cfg)
        return asdict(ev)

    def add_number(
        self,
        result: str,
        cfg: ModelConfig,
        tanggal: str | None = None,
        hari: str | None = None,
        pasaran: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            clean = validate_result(result)
            records_before = load_records(self.data_path)
            ev = evaluate_draw(records_before, clean, config=cfg)
            new_rec = add_record(
                result=clean,
                path=self.data_path,
                tanggal=tanggal or None,
                hari=hari or None,
                pasaran=pasaran or None,
            )
            # Invalidate caches
            self._randomness_cache = None
            self._backtest_cache.clear()

        overview = self.get_overview(cfg)
        return {
            "saved": asdict(new_rec),
            "evaluation": asdict(ev),
            "overview": overview,
        }


def make_handler(state: DashboardState) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Ringkas log di terminal
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self._send_json({"error": "File tidak ditemukan"}, status=HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            content_type = mime or "application/octet-stream"
            if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
                content_type += "; charset=utf-8"
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Header Content-Length tidak valid.") from exc
            if length < 0 or length > MAX_JSON_BODY_BYTES:
                raise ValueError(f"Ukuran body JSON tidak valid (maks {MAX_JSON_BODY_BYTES} byte).")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Body JSON harus berupa objek key-value ({...}).")
            return parsed

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    self._send_file(WEB_DIR / "index.html")
                    return
                if path.startswith("/static/"):
                    rel = path.removeprefix("/static/")
                    web_root = WEB_DIR.resolve()
                    target = (web_root / rel).resolve()
                    if not target.is_relative_to(web_root):
                        self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                        return
                    self._send_file(target)
                    return
                if path == "/api/overview":
                    cfg = _parse_model_params(query)
                    top_k = max(10, min(200, int(query.get("top", ["50"])[0])))
                    self._send_json(state.get_overview(cfg, top_k=top_k))
                    return
                if path == "/api/backtest":
                    start = max(10, int(query.get("start", ["40"])[0]))
                    self._send_json(state.get_backtest(start_index=start))
                    return
                if path == "/api/lookup":
                    num = query.get("number", [""])[0]
                    cfg = _parse_model_params(query)
                    self._send_json(state.eval_number(num, cfg))
                    return
                self._send_json({"error": f"Endpoint tidak dikenal: {path}"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            try:
                body = self._read_json_body()
                cfg = _parse_model_params(query, body)
                if path == "/api/eval":
                    num = str(body.get("result", ""))
                    self._send_json(state.eval_number(num, cfg))
                    return
                if path == "/api/add":
                    num = str(body.get("result", ""))
                    payload = state.add_number(
                        result=num,
                        cfg=cfg,
                        tanggal=body.get("tanggal"),
                        hari=body.get("hari"),
                        pasaran=body.get("pasaran"),
                    )
                    self._send_json(payload)
                    return
                self._send_json({"error": f"Endpoint tidak dikenal: {path}"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return DashboardHandler


def create_server(
    data_path: Path = DEFAULT_DATA_PATH,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ReusableThreadingHTTPServer:
    state = DashboardState(data_path=data_path)
    handler = make_handler(state)
    return ReusableThreadingHTTPServer((host, port), handler)


def serve_dashboard(
    data_path: Path = DEFAULT_DATA_PATH,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    server = create_server(data_path=data_path, host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print("=" * 72)
    print("  ALGORITMA ANGKA — Web Analytics Dashboard")
    print("=" * 72)
    print(f"  URL Dashboard : {url}")
    print(f"  File Data     : {data_path}")
    print("  Tekan Ctrl+C untuk menghentikan server.")
    print("=" * 72)

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.")
    finally:
        server.server_close()
    return 0
