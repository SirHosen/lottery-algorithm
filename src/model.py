"""Model probabilistik Hierarchical Bayes + Structural Mixture, Adaptive BMA (Fixed-Share),
evaluator pre-draw, serta walk-forward backtester dengan metrik proper scoring (Brier, log-loss CI,
kalibrasi, dan benchmark strategi Overdue/Hot/Cold sesuai Edisi 2.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .parser import DrawRecord, validate_result
from .stats_math import (
    Z_95,
    brier_score_multiclass,
    classify_pattern,
    expected_value_metrics,
    normal_two_sided_p,
    shannon_entropy_bits,
    wilson_interval,
)

UNIFORM_BITS_4D = 4.0 * math.log2(10.0)  # 13.287712379549449 bits
UNIFORM_BRIER_POS = 0.9  # (K - 1) / K untuk K = 10


@dataclass(frozen=True)
class ModelConfig:
    name: str = "Hier-Pos + Structural + Recency"
    alpha_global: float = 10.0
    m_pos: float | None = 100.0  # None => pooled global (sama untuk 4 posisi)
    m_p01: float = 20.0
    use_structural: bool = True
    decay: float = 0.99  # 1.0 => tanpa peluruhan waktu


BMA_DEFAULT_EXPERTS: tuple[tuple[str, ModelConfig | None], ...] = (
    ("Uniform Random", None),
    ("Pooled+Struct(1.00)", ModelConfig(name="Pooled+Struct(1.00)", m_pos=None, use_structural=True, decay=1.0)),
    ("Hier(100)+Struct(0.99)", ModelConfig(name="Hier(100)+Struct(0.99)", m_pos=100.0, use_structural=True, decay=0.99)),
    ("Hier(100)+Struct(0.93)", ModelConfig(name="Hier(100)+Struct(0.93)", m_pos=100.0, use_structural=True, decay=0.93)),
    ("Pooled(0.90)", ModelConfig(name="Pooled(0.90)", m_pos=None, use_structural=False, decay=0.90)),
)


@dataclass
class ForecastResult:
    config: ModelConfig
    n_train: int
    effective_n: float
    last_periode: int
    next_periode: int
    probs_4d: list[float]  # panjang 10.000, jumlah eksak = 1.0
    global_probs: list[float]  # panjang 10
    pos_probs: list[list[float]]  # 4 x 10 (marginal eksak dari probs_4d)
    head_2d_probs: list[float]  # 100 (AS-KOP)
    tail_2d_probs: list[float]  # 100 (KEPALA-EKOR)
    learned_weights: dict[str, float]
    entropy_bits: float
    effective_space: float
    gain_bits_vs_uniform: float
    expert_weights: dict[str, float] = field(default_factory=dict)

    def top_4d(
        self,
        k: int = 20,
        predicate: Callable[[int, int, int, int], bool] | None = None,
    ) -> list[tuple[str, float, float, list[str]]]:
        """Daftar Top-K kombinasi 4D: (angka, prob, lift_vs_uniform, pattern_tags)."""
        items: list[tuple[float, int]] = []
        for v, pr in enumerate(self.probs_4d):
            if predicate is not None:
                d0, d1, d2, d3 = v // 1000, (v // 100) % 10, (v // 10) % 10, v % 10
                if not predicate(d0, d1, d2, d3):
                    continue
            items.append((pr, v))
        items.sort(key=lambda x: (-x[0], x[1]))
        out: list[tuple[str, float, float, list[str]]] = []
        for pr, v in items[:k]:
            s = f"{v:04d}"
            digits = (v // 1000, (v // 100) % 10, (v // 10) % 10, v % 10)
            out.append((s, pr, pr / 0.0001, classify_pattern(digits)))
        return out

    def top_2d(self, which: str = "tail", k: int = 15) -> list[tuple[str, float, float]]:
        """Daftar Top-K 2D ('tail' atau 'head'): (angka_2d, prob, lift_vs_uniform)."""
        arr = self.tail_2d_probs if which == "tail" else self.head_2d_probs
        ranked = sorted(range(100), key=lambda x: (-arr[x], x))
        return [(f"{x:02d}", arr[x], arr[x] / 0.01) for x in ranked[:k]]

    def ranked_digits_per_pos(self) -> list[list[tuple[int, float, float]]]:
        """Untuk tiap posisi 0..3, urutkan digit 0..9 dari probabilitas tertinggi."""
        result = []
        for pos in range(4):
            probs = self.pos_probs[pos]
            ranked = sorted(range(10), key=lambda d: (-probs[d], d))
            result.append([(d, probs[d], probs[d] / 0.1) for d in ranked])
        return result


@dataclass
class DrawEvaluation:
    result: str
    target_periode: int
    prob_4d: float
    lift_4d: float
    rank_4d: int  # 1 = tertinggi
    percentile_4d: float  # 0% = teratas, 100% = terbawah
    surprise_bits: float
    delta_bits_vs_uniform: float  # > 0 berarti model menang atas random uniform
    pos_details: list[dict[str, object]]
    head_2d_rank: int
    head_2d_prob: float
    tail_2d_rank: int
    tail_2d_prob: float
    pattern_tags: list[str]
    previous_exact_periods: list[int]
    hamming_to_last: int
    last_result: str
    model_name: str = ""
    brier_pos_avg: float = 0.0


@dataclass
class BacktestSummary:
    model_name: str
    n_evaluated: int
    avg_bits: float
    gain_bits_vs_uniform: float
    gain_ci95_half: float
    gain_z: float
    gain_p_value: float
    cumulative_gain_bits: float
    effective_space: float
    brier_pos_avg: float
    pos_top1: float
    pos_top3: float
    pos_top3_ci95: tuple[float, float]
    pos_top5: float
    tail2d_top10: float
    tail2d_top10_ci95: tuple[float, float]
    tail2d_top25: float
    top4d_100: float
    top4d_500: float
    top4d_1000: float
    top4d_1000_ci95: tuple[float, float]


@dataclass
class FullBacktestReport:
    n_records: int
    start_index: int
    n_evaluated: int
    alpha_mix: float
    models: list[BacktestSummary]
    bma_weight_history: list[dict[str, object]]
    bma_current_weights: dict[str, float]
    bma_alpha_sensitivity: list[dict[str, float]]
    calibration_bins: list[dict[str, float | int | str]]
    strategy_benchmarks_2d: list[dict[str, object]]
    ev_examples: list[dict[str, float | str]]


def _summarize_pmf(
    probs_4d: list[float],
    config: ModelConfig,
    n_train: int,
    effective_n: float,
    last_periode: int,
    global_probs: list[float],
    learned_weights: dict[str, float],
    expert_weights: dict[str, float] | None = None,
) -> ForecastResult:
    total_p = sum(probs_4d)
    norm_4d = [p / total_p for p in probs_4d]

    pos_probs = [[0.0] * 10 for _ in range(4)]
    head_2d = [0.0] * 100
    tail_2d = [0.0] * 100
    for v, pr in enumerate(norm_4d):
        pos_probs[0][v // 1000] += pr
        pos_probs[1][(v // 100) % 10] += pr
        pos_probs[2][(v // 10) % 10] += pr
        pos_probs[3][v % 10] += pr
        head_2d[v // 100] += pr
        tail_2d[v % 100] += pr

    ent = shannon_entropy_bits(norm_4d)
    return ForecastResult(
        config=config,
        n_train=n_train,
        effective_n=effective_n,
        last_periode=last_periode,
        next_periode=last_periode + 1,
        probs_4d=norm_4d,
        global_probs=global_probs,
        pos_probs=pos_probs,
        head_2d_probs=head_2d,
        tail_2d_probs=tail_2d,
        learned_weights=learned_weights,
        entropy_bits=ent,
        effective_space=2.0 ** ent,
        gain_bits_vs_uniform=UNIFORM_BITS_4D - ent,
        expert_weights=dict(expert_weights or {}),
    )


def fit_forecast(records: Sequence[DrawRecord], config: ModelConfig | None = None) -> ForecastResult:
    """Bangun distribusi probabilitas eksak 10.000 kombinasi 4D untuk periode berikutnya."""
    if config is None:
        config = ModelConfig()
    if not (math.isfinite(config.decay) and 0.0 < config.decay <= 1.0):
        raise ValueError(f"decay harus berhingga dalam (0, 1], diterima: {config.decay!r}")
    if not (math.isfinite(config.alpha_global) and config.alpha_global > 0.0):
        raise ValueError(f"alpha_global harus berhingga dan > 0, diterima: {config.alpha_global!r}")
    if config.m_pos is not None and not (math.isfinite(config.m_pos) and config.m_pos > 0.0):
        raise ValueError(f"m_pos harus None atau angka berhingga > 0, diterima: {config.m_pos!r}")
    if not (math.isfinite(config.m_p01) and config.m_p01 > 0.0):
        raise ValueError(f"m_p01 harus berhingga dan > 0, diterima: {config.m_p01!r}")
    h = len(records)
    if h == 0:
        raise ValueError("Dataset kosong.")

    w_all = [config.alpha_global] * 10
    w_pos = [[0.0] * 10 for _ in range(4)]
    tot_w = 0.0
    n_abab_w = 0.0
    n_p01_w = 0.0
    n_aabb_w = 0.0

    for idx, rec in enumerate(records):
        wt = config.decay ** (h - 1 - idx)
        tot_w += wt
        d0, d1, d2, d3 = rec.digits
        w_all[d0] += wt
        w_all[d1] += wt
        w_all[d2] += wt
        w_all[d3] += wt
        w_pos[0][d0] += wt
        w_pos[1][d1] += wt
        w_pos[2][d2] += wt
        w_pos[3][d3] += wt
        if d0 == d2 and d1 == d3:
            n_abab_w += wt
        if d0 == d1:
            n_p01_w += wt
        if d0 == d1 and d2 == d3 and d0 != d2:
            n_aabb_w += wt

    denom_all = 4.0 * tot_w + 10.0 * config.alpha_global
    p_global = [x / denom_all for x in w_all]

    if config.m_pos is None:
        p_pos_raw = [p_global[:] for _ in range(4)]
    else:
        m_pos = config.m_pos
        p_pos_raw = [
            [(w_pos[pos][d] + m_pos * p_global[d]) / (tot_w + m_pos) for d in range(10)]
            for pos in range(4)
        ]

    probs_4d = [0.0] * 10000
    learned_weights: dict[str, float] = {
        "w_base": 1.0,
        "w_abab": 0.0,
        "w_aabb": 0.0,
        "emp_p01": 0.0,
        "base_p01": 0.0,
    }

    if not config.use_structural:
        for v in range(10000):
            d0, d1, d2, d3 = v // 1000, (v // 100) % 10, (v // 10) % 10, v % 10
            probs_4d[v] = p_pos_raw[0][d0] * p_pos_raw[1][d1] * p_pos_raw[2][d2] * p_pos_raw[3][d3]
    else:
        base_p01 = sum(p_pos_raw[0][a] * p_pos_raw[1][a] for a in range(10))
        emp_p01 = (n_p01_w + config.m_p01 * base_p01) / (tot_w + config.m_p01)
        scale_eq = emp_p01 / base_p01 if base_p01 > 0 else 1.0
        scale_neq = (1.0 - emp_p01) / (1.0 - base_p01) if base_p01 < 1.0 else 1.0

        p01 = [[0.0] * 10 for _ in range(10)]
        for a in range(10):
            for b in range(10):
                p01[a][b] = p_pos_raw[0][a] * p_pos_raw[1][b] * (scale_eq if a == b else scale_neq)

        base_abab = sum(p01[a][b] * p_pos_raw[2][a] * p_pos_raw[3][b] for a in range(10) for b in range(10))
        emp_abab = (n_abab_w + 0.5) / (tot_w + 25.0)
        w_abab = max(0.0, emp_abab - base_abab)

        base_aabb = sum(
            p01[a][a] * p_pos_raw[2][b] * p_pos_raw[3][b]
            for a in range(10)
            for b in range(10)
            if a != b
        )
        emp_aabb = (n_aabb_w + 0.5) / (tot_w + 25.0)
        w_aabb = max(0.0, emp_aabb - base_aabb)

        if w_abab + w_aabb > 0.5:
            scale = 0.5 / (w_abab + w_aabb)
            w_abab *= scale
            w_aabb *= scale
        w_base = 1.0 - w_abab - w_aabb

        abab_norm = sum(p01[a][b] for a in range(10) for b in range(10))
        aabb_norm = sum(
            p01[a][a] * p_pos_raw[2][b] * p_pos_raw[3][b]
            for a in range(10)
            for b in range(10)
            if a != b
        )

        for v in range(10000):
            d0, d1, d2, d3 = v // 1000, (v // 100) % 10, (v // 10) % 10, v % 10
            pr = w_base * p01[d0][d1] * p_pos_raw[2][d2] * p_pos_raw[3][d3]
            if d0 == d2 and d1 == d3 and abab_norm > 0:
                pr += w_abab * (p01[d0][d1] / abab_norm)
            if d0 == d1 and d2 == d3 and d0 != d2 and aabb_norm > 0:
                pr += w_aabb * (p01[d0][d0] * p_pos_raw[2][d2] * p_pos_raw[3][d2] / aabb_norm)
            probs_4d[v] = pr

        learned_weights = {
            "w_base": w_base,
            "w_abab": w_abab,
            "w_aabb": w_aabb,
            "emp_p01": emp_p01,
            "base_p01": base_p01,
        }

    return _summarize_pmf(
        probs_4d=probs_4d,
        config=config,
        n_train=h,
        effective_n=tot_w,
        last_periode=records[-1].periode,
        global_probs=p_global,
        learned_weights=learned_weights,
    )


def _validate_alpha_mix(alpha_mix: float) -> float:
    try:
        alpha = float(alpha_mix)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha_mix harus probabilitas berhingga dalam [0,1].") from exc
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha_mix harus probabilitas berhingga dalam [0,1].")
    return alpha


def compute_bma_weights(
    records: Sequence[DrawRecord],
    start_index: int = 40,
    alpha_mix: float = 0.05,
    experts: Sequence[tuple[str, ModelConfig | None]] = BMA_DEFAULT_EXPERTS,
) -> tuple[list[float], list[dict[str, object]]]:
    """Hitung bobot Adaptive Bayesian Model Averaging (Fixed-Share) hanya dari data historis."""
    alpha_mix = _validate_alpha_mix(alpha_mix)
    k = len(experts)
    weights = [1.0 / k] * k
    n = len(records)
    if n <= start_index + 2:
        start_index = max(5, n // 3)
    if n <= start_index:
        return weights, []

    history: list[dict[str, object]] = []
    for t in range(start_index, n):
        hist = records[:t]
        val = records[t].val
        p_exp = [
            0.0001 if cfg is None else fit_forecast(hist, config=cfg).probs_4d[val]
            for _, cfg in experts
        ]
        # Simpan snapshot bobot SEBELUM mengamati periode t
        snap: dict[str, object] = {
            "periode": records[t].periode,
            "weights": {experts[i][0]: round(weights[i], 4) for i in range(k)},
        }
        history.append(snap)

        # Update posterior Bayes + Fixed-Share mixing (adaptif terhadap regime shift)
        post = [weights[i] * p_exp[i] for i in range(k)]
        sp = sum(post)
        if sp > 0:
            post = [x / sp for x in post]
        else:
            post = [1.0 / k] * k
        weights = [(1.0 - alpha_mix) * x + alpha_mix / k for x in post]

    return weights, history


def fit_adaptive_bma(
    records: Sequence[DrawRecord],
    start_index: int = 40,
    alpha_mix: float = 0.05,
    experts: Sequence[tuple[str, ModelConfig | None]] = BMA_DEFAULT_EXPERTS,
) -> ForecastResult:
    """Bangun prediksi campuran Adaptive BMA (Fixed-Share) yang otomatis menaikkan bobot Uniform saat regime bergeser."""
    h = len(records)
    if h == 0:
        raise ValueError("Dataset kosong.")

    weights, _ = compute_bma_weights(records, start_index=start_index, alpha_mix=alpha_mix, experts=experts)
    expert_forecasts: list[ForecastResult | None] = [
        None if cfg is None else fit_forecast(records, config=cfg)
        for _, cfg in experts
    ]

    probs_4d = [0.0] * 10000
    global_probs = [0.0] * 10
    eff_n = 0.0
    lw_agg = {"w_base": 0.0, "w_abab": 0.0, "w_aabb": 0.0, "emp_p01": 0.0, "base_p01": 0.0}

    for w, fc in zip(weights, expert_forecasts):
        if fc is None:
            unif_p = 0.0001
            for v in range(10000):
                probs_4d[v] += w * unif_p
            for d in range(10):
                global_probs[d] += w * 0.1
            lw_agg["w_base"] += w
            lw_agg["emp_p01"] += w * 0.1
            lw_agg["base_p01"] += w * 0.1
        else:
            for v, pr in enumerate(fc.probs_4d):
                probs_4d[v] += w * pr
            for d in range(10):
                global_probs[d] += w * fc.global_probs[d]
            eff_n += w * fc.effective_n
            for key in lw_agg:
                lw_agg[key] += w * fc.learned_weights.get(key, 0.0)

    exp_w_dict = {experts[i][0]: round(weights[i], 4) for i in range(len(experts))}
    cfg_bma = ModelConfig(
        name=f"Adaptive BMA (Fixed-Share α={alpha_mix:.2f})",
        m_pos=None,
        use_structural=True,
        decay=1.0,
    )
    return _summarize_pmf(
        probs_4d=probs_4d,
        config=cfg_bma,
        n_train=h,
        effective_n=eff_n,
        last_periode=records[-1].periode,
        global_probs=global_probs,
        learned_weights=lw_agg,
        expert_weights=exp_w_dict,
    )


def evaluate_draw_with_forecast(
    records_before: Sequence[DrawRecord],
    forecast: ForecastResult,
    new_result: str,
) -> DrawEvaluation:
    """Evaluasi angka baru terhadap objek ForecastResult yang sudah dibuat *sebelum* angka diketahui."""
    clean = validate_result(new_result)
    val = int(clean)
    digits = (int(clean[0]), int(clean[1]), int(clean[2]), int(clean[3]))
    prob_4d = forecast.probs_4d[val]
    rank_4d = rank_desc_tiebreak(forecast.probs_4d, val)
    percentile_4d = (rank_4d / 10000.0) * 100.0
    surprise = -math.log2(prob_4d) if prob_4d > 0 else float("inf")
    delta_bits = UNIFORM_BITS_4D - surprise

    pos_details: list[dict[str, object]] = []
    briers: list[float] = []
    for pos in range(4):
        d = digits[pos]
        pr = forecast.pos_probs[pos][d]
        rk = rank_desc_tiebreak(forecast.pos_probs[pos], d)
        briers.append(brier_score_multiclass(forecast.pos_probs[pos], d))
        pos_details.append(
            {
                "pos": pos,
                "digit": d,
                "prob": pr,
                "lift": pr / 0.1,
                "rank": rk,
                "in_top1": rk <= 1,
                "in_top3": rk <= 3,
                "in_top5": rk <= 5,
            }
        )

    h2 = val // 100
    t2 = val % 100
    h2_prob = forecast.head_2d_probs[h2]
    t2_prob = forecast.tail_2d_probs[t2]
    h2_rank = rank_desc_tiebreak(forecast.head_2d_probs, h2)
    t2_rank = rank_desc_tiebreak(forecast.tail_2d_probs, t2)

    prev_exact = [r.periode for r in records_before if r.result == clean]
    last_rec = records_before[-1]
    hamming_last = sum(1 for p in range(4) if digits[p] != last_rec.digits[p])

    return DrawEvaluation(
        result=clean,
        target_periode=forecast.next_periode,
        prob_4d=prob_4d,
        lift_4d=prob_4d / 0.0001,
        rank_4d=rank_4d,
        percentile_4d=percentile_4d,
        surprise_bits=surprise,
        delta_bits_vs_uniform=delta_bits,
        pos_details=pos_details,
        head_2d_rank=h2_rank,
        head_2d_prob=h2_prob,
        tail_2d_rank=t2_rank,
        tail_2d_prob=t2_prob,
        pattern_tags=classify_pattern(digits),
        previous_exact_periods=prev_exact,
        hamming_to_last=hamming_last,
        last_result=last_rec.result,
        model_name=forecast.config.name,
        brier_pos_avg=sum(briers) / 4.0,
    )


def evaluate_draw(
    records_before: Sequence[DrawRecord],
    new_result: str,
    config: ModelConfig | None = None,
    use_bma: bool = False,
    alpha_mix: float = 0.05,
) -> DrawEvaluation:
    """Evaluasi 1 angka keluaran baru terhadap prediksi yang dibuat HANYA dari data sebelumnya."""
    if use_bma:
        forecast = fit_adaptive_bma(records_before, alpha_mix=alpha_mix)
    else:
        forecast = fit_forecast(records_before, config=config)
    return evaluate_draw_with_forecast(records_before, forecast, new_result)


def rank_desc_tiebreak(values: Sequence[float], target_idx: int) -> int:
    """Rank 1-based dari himpunan tepat-k: probabilitas turun lalu indeks naik."""
    if target_idx < 0 or target_idx >= len(values):
        raise IndexError("target_idx di luar distribusi probabilitas.")
    target = values[target_idx]
    return 1 + sum(1 for i, value in enumerate(values) if value > target or (value == target and i < target_idx))


def _gain_stats(loss_list: Sequence[float]) -> tuple[float, float, float, float, float]:
    """Mengembalikan (avg_bits, gain_vs_unif, ci95_half, z_score, p_two_sided)."""
    m = len(loss_list)
    deltas = [UNIFORM_BITS_4D - x for x in loss_list]
    mu = sum(deltas) / m
    if m < 2:
        return sum(loss_list) / m, mu, 0.0, 0.0, 1.0
    var = sum((d - mu) ** 2 for d in deltas) / (m - 1)
    se = math.sqrt(var / m)
    z = mu / se if se > 0.0 else 0.0
    return sum(loss_list) / m, mu, Z_95 * se, z, normal_two_sided_p(z)


def _build_summary(
    name: str,
    loss_list: list[float],
    brier_sum: float,
    t1: int,
    t3: int,
    t5: int,
    t2_10: int,
    t2_25: int,
    t4_100: int,
    t4_500: int,
    t4_1000: int,
) -> BacktestSummary:
    m = len(loss_list)
    avg_b, gain, ci_half, z, pv = _gain_stats(loss_list)
    return BacktestSummary(
        model_name=name,
        n_evaluated=m,
        avg_bits=avg_b,
        gain_bits_vs_uniform=gain,
        gain_ci95_half=ci_half,
        gain_z=z,
        gain_p_value=pv,
        cumulative_gain_bits=gain * m,
        effective_space=2.0 ** avg_b,
        brier_pos_avg=brier_sum / (4.0 * m),
        pos_top1=t1 / (4.0 * m),
        pos_top3=t3 / (4.0 * m),
        pos_top3_ci95=wilson_interval(t3, 4 * m, Z_95),
        pos_top5=t5 / (4.0 * m),
        tail2d_top10=t2_10 / m,
        tail2d_top10_ci95=wilson_interval(t2_10, m, Z_95),
        tail2d_top25=t2_25 / m,
        top4d_100=t4_100 / m,
        top4d_500=t4_500 / m,
        top4d_1000=t4_1000 / m,
        top4d_1000_ci95=wilson_interval(t4_1000, m, Z_95),
    )


def run_full_backtest_suite(
    records: Sequence[DrawRecord],
    start_index: int = 40,
    alpha_mix: float = 0.05,
) -> FullBacktestReport:
    """Jalankan walk-forward out-of-sample lengkap (single-pass efisien!) standar Edisi 2.0:
    - Proper scoring rules: Log-Loss (bits), Brier Score multi-kelas
    - Ketidakpastian: CI95 atas delta log-loss per draw vs Uniform, z-score,
      p-value, & Wilson 95% CI untuk hit-rate
    - Adaptive BMA (Fixed-Share) + riwayat bobot + sensitivitas alpha_mix
    - Tabel kalibrasi (reliability diagram) untuk probabilitas digit
    - Benchmark strategi komunitas (Overdue / Hot / Cold 2D Tail) vs baseline 10%
    - Contoh Nilai Harapan (EV) & titik impas (Eq. 10.1)
    """
    alpha_mix = _validate_alpha_mix(alpha_mix)
    n = len(records)
    if n < 2:
        raise ValueError("Walk-forward memerlukan minimal 2 record (satu latih dan satu uji).")
    if start_index < 1 or start_index >= n:
        raise ValueError(f"start_index harus berada dalam 1..{n - 1}, diterima: {start_index}.")
    m = n - start_index

    experts = BMA_DEFAULT_EXPERTS
    k_exp = len(experts)
    bma_w = [1.0 / k_exp] * k_exp

    # Akumulator untuk tiap expert (indeks 0..k_exp-1) dan BMA (indeks k_exp)
    names = [
        "1. Uniform Random (teoretis)",
        "2. Pooled + Structural (decay=1.00)",
        "3. Hier-Pos(100) + Struct (decay=0.99)",
        "4. Hier-Pos(100) + Struct (decay=0.93)",
        "5. Pooled Digit Bias (decay=0.90)",
        f"6. Adaptive BMA (Fixed-Share α={alpha_mix:.2f})",
    ]
    n_models = k_exp + 1
    losses: list[list[float]] = [[] for _ in range(n_models)]
    briers = [0.0] * n_models
    t1 = [0] * n_models
    t3 = [0] * n_models
    t5 = [0] * n_models
    t2_10 = [0] * n_models
    t2_25 = [0] * n_models
    t4_100 = [0] * n_models
    t4_500 = [0] * n_models
    t4_1000 = [0] * n_models

    # Simpan probabilitas expert per periode untuk uji sensitivitas alpha_mix
    p_matrix: list[list[float]] = []
    weight_history: list[dict[str, object]] = []

    # Kalibrasi digit (BMA)
    cal_edges = [(0.0, 0.08), (0.08, 0.10), (0.10, 0.12), (0.12, 0.15), (0.15, 1.0)]
    cal_pred_sum = [0.0] * len(cal_edges)
    cal_hit_sum = [0] * len(cal_edges)
    cal_cnt = [0] * len(cal_edges)

    # Strategi komunitas 2D Tail (Top-10 dari 100 string, baseline 10%)
    hits_overdue = 0
    hits_hot = 0
    hits_cold = 0
    hits_bma_2d = 0

    for t in range(start_index, n):
        hist = records[:t]
        rec = records[t]
        val = rec.val
        tail_val = val % 100
        digits = rec.digits

        # Simpan bobot BMA SEBELUM melihat rec[t]
        weight_history.append(
            {
                "periode": rec.periode,
                "weights": {experts[i][0]: round(bma_w[i], 4) for i in range(k_exp)},
            }
        )

        # Prediksi dari setiap expert
        fcs: list[ForecastResult | None] = [
            None if cfg is None else fit_forecast(hist, config=cfg)
            for _, cfg in experts
        ]

        # 0. Uniform Random (teoretis eksak pada metrik ranking, 0.0001 pada probabilitas)
        losses[0].append(UNIFORM_BITS_4D)
        briers[0] += 4.0 * UNIFORM_BRIER_POS

        # Expert 1..k_exp-1
        p_row = [0.0001]
        for idx in range(1, k_exp):
            fc = fcs[idx]
            assert fc is not None
            p_true = fc.probs_4d[val]
            p_row.append(p_true)
            losses[idx].append(-math.log2(p_true))
            for pos in range(4):
                briers[idx] += brier_score_multiclass(fc.pos_probs[pos], digits[pos])
                rk = rank_desc_tiebreak(fc.pos_probs[pos], digits[pos])
                if rk <= 1.0:
                    t1[idx] += 1
                if rk <= 3.0:
                    t3[idx] += 1
                if rk <= 5.0:
                    t5[idx] += 1
            r2 = rank_desc_tiebreak(fc.tail_2d_probs, tail_val)
            if r2 <= 10.0:
                t2_10[idx] += 1
            if r2 <= 25.0:
                t2_25[idx] += 1
            r4 = rank_desc_tiebreak(fc.probs_4d, val)
            if r4 <= 100.0:
                t4_100[idx] += 1
            if r4 <= 500.0:
                t4_500[idx] += 1
            if r4 <= 1000.0:
                t4_1000[idx] += 1

        p_matrix.append(p_row)

        # Adaptive BMA mixture (indeks k_exp)
        bma_idx = k_exp
        p_bma = sum(bma_w[i] * p_row[i] for i in range(k_exp))
        losses[bma_idx].append(-math.log2(p_bma))

        # Marginal posisi & 2D tail BMA (tidak perlu bangun 10.000 elemen penuh saat backtest!)
        bma_pos = [[0.0] * 10 for _ in range(4)]
        bma_tail = [0.0] * 100
        for i in range(k_exp):
            wi = bma_w[i]
            fc = fcs[i]
            if fc is None:
                for pos in range(4):
                    for d in range(10):
                        bma_pos[pos][d] += wi * 0.1
                for x in range(100):
                    bma_tail[x] += wi * 0.01
            else:
                for pos in range(4):
                    for d in range(10):
                        bma_pos[pos][d] += wi * fc.pos_probs[pos][d]
                for x in range(100):
                    bma_tail[x] += wi * fc.tail_2d_probs[x]

        for pos in range(4):
            briers[bma_idx] += brier_score_multiclass(bma_pos[pos], digits[pos])
            rk = rank_desc_tiebreak(bma_pos[pos], digits[pos])
            if rk <= 1.0:
                t1[bma_idx] += 1
            if rk <= 3.0:
                t3[bma_idx] += 1
            if rk <= 5.0:
                t5[bma_idx] += 1
            # Catat kalibrasi untuk tiap digit
            for d in range(10):
                pd = bma_pos[pos][d]
                hit = 1 if digits[pos] == d else 0
                for b_i, (lo, hi) in enumerate(cal_edges):
                    if lo <= pd < hi or (b_i == len(cal_edges) - 1 and pd >= lo):
                        cal_pred_sum[b_i] += pd
                        cal_hit_sum[b_i] += hit
                        cal_cnt[b_i] += 1
                        break

        r2_bma = rank_desc_tiebreak(bma_tail, tail_val)
        if r2_bma <= 10.0:
            t2_10[bma_idx] += 1
            hits_bma_2d += 1
        if r2_bma <= 25.0:
            t2_25[bma_idx] += 1

        # Hitung rank 4D BMA dari urutan eksak kandidat (tie-break nomor naik).
        r4_bma = 1 + sum(
            1
            for v in range(10000)
            if (pv := bma_w[0] * 0.0001 + sum(bma_w[i] * fcs[i].probs_4d[v] for i in range(1, k_exp))) > p_bma  # type: ignore[union-attr]
            or (pv == p_bma and v < val)
        )
        if r4_bma <= 100.0:
            t4_100[bma_idx] += 1
        if r4_bma <= 500.0:
            t4_500[bma_idx] += 1
        if r4_bma <= 1000.0:
            t4_1000[bma_idx] += 1

        # Update bobot BMA (Bayesian posterior + Fixed-Share mixing)
        post = [bma_w[i] * p_row[i] for i in range(k_exp)]
        sp = sum(post)
        post = [x / sp for x in post] if sp > 0 else [1.0 / k_exp] * k_exp
        bma_w = [(1.0 - alpha_mix) * x + alpha_mix / k_exp for x in post]

        # Benchmark strategi komunitas 2D Tail (Top-10 dari 100 string, baseline 10%)
        last_seen = [-1] * 100
        freq_2d = [0] * 100
        for idx_h, r_h in enumerate(hist):
            tv = r_h.val % 100
            last_seen[tv] = idx_h
            freq_2d[tv] += 1
        overdue_10 = set(sorted(range(100), key=lambda x: (last_seen[x], x))[:10])
        hot_10 = set(sorted(range(100), key=lambda x: (-freq_2d[x], x))[:10])
        cold_10 = set(sorted(range(100), key=lambda x: (freq_2d[x], x))[:10])
        if tail_val in overdue_10:
            hits_overdue += 1
        if tail_val in hot_10:
            hits_hot += 1
        if tail_val in cold_10:
            hits_cold += 1

    # Susun ringkasan semua model
    models: list[BacktestSummary] = [
        BacktestSummary(
            model_name=names[0],
            n_evaluated=m,
            avg_bits=UNIFORM_BITS_4D,
            gain_bits_vs_uniform=0.0,
            gain_ci95_half=0.0,
            gain_z=0.0,
            gain_p_value=1.0,
            cumulative_gain_bits=0.0,
            effective_space=10000.0,
            brier_pos_avg=UNIFORM_BRIER_POS,
            pos_top1=0.10,
            pos_top3=0.30,
            pos_top3_ci95=(0.30, 0.30),
            pos_top5=0.50,
            tail2d_top10=0.10,
            tail2d_top10_ci95=(0.10, 0.10),
            tail2d_top25=0.25,
            top4d_100=0.01,
            top4d_500=0.05,
            top4d_1000=0.10,
            top4d_1000_ci95=(0.10, 0.10),
        )
    ]
    for idx in range(1, n_models):
        models.append(
            _build_summary(
                name=names[idx],
                loss_list=losses[idx],
                brier_sum=briers[idx],
                t1=t1[idx],
                t3=t3[idx],
                t5=t5[idx],
                t2_10=t2_10[idx],
                t2_25=t2_25[idx],
                t4_100=t4_100[idx],
                t4_500=t4_500[idx],
                t4_1000=t4_1000[idx],
            )
        )

    # Sensitivitas alpha_mix (memastikan hasil bukan cherry-picking 1 nilai)
    alpha_sens = []
    for am in (0.00, 0.01, 0.02, 0.05, 0.10, 0.15):
        ws = [1.0 / k_exp] * k_exp
        ls = []
        for p_row in p_matrix:
            p_m = sum(wi * pi for wi, pi in zip(ws, p_row))
            ls.append(-math.log2(p_m))
            post = [wi * pi for wi, pi in zip(ws, p_row)]
            sp = sum(post)
            post = [x / sp for x in post] if sp > 0 else [1.0 / k_exp] * k_exp
            ws = [(1.0 - am) * x + am / k_exp for x in post]
        avg_am, gain_am, _, _, p_am = _gain_stats(ls)
        alpha_sens.append(
            {
                "alpha_mix": am,
                "avg_bits": round(avg_am, 4),
                "gain_bits": round(gain_am, 4),
                "p_value": round(p_am, 4),
                "final_w_uniform": round(ws[0], 3),
            }
        )

    # Kalibrasi (reliability diagram)
    calibration_bins = []
    for b_i, (lo, hi) in enumerate(cal_edges):
        cnt = cal_cnt[b_i]
        label = f"<{hi*100:.0f}%" if b_i == 0 else (f"≥{lo*100:.0f}%" if b_i == len(cal_edges) - 1 else f"{lo*100:.0f}–{hi*100:.0f}%")
        if cnt > 0:
            avg_p = cal_pred_sum[b_i] / cnt
            emp_f = cal_hit_sum[b_i] / cnt
            w_lo, w_hi = wilson_interval(cal_hit_sum[b_i], cnt, Z_95)
        else:
            avg_p = emp_f = w_lo = w_hi = 0.0
        calibration_bins.append(
            {
                "label": label,
                "n": cnt,
                "avg_predicted": round(avg_p, 4),
                "actual_rate": round(emp_f, 4),
                "wilson_lo": round(w_lo, 4),
                "wilson_hi": round(w_hi, 4),
            }
        )

    # Benchmark strategi komunitas (2D Tail Top-10, baseline 10%)
    def _strat_row(label: str, hits: int) -> dict[str, object]:
        rate = hits / m
        lo, hi = wilson_interval(hits, m, Z_95)
        se = math.sqrt(0.10 * 0.90 / m)
        z = (rate - 0.10) / se if se > 0 else 0.0
        return {
            "strategy": label,
            "hits": hits,
            "trials": m,
            "rate": round(rate, 4),
            "baseline": 0.10,
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "z": round(z, 2),
            "p_value": round(normal_two_sided_p(z), 4),
        }

    strategy_benchmarks_2d = [
        _strat_row("Overdue (10 terlama absen)", hits_overdue),
        _strat_row("Cold (10 tersedikit)", hits_cold),
        _strat_row("Hot (10 tersering)", hits_hot),
        _strat_row("Adaptive BMA (Top-10 2D)", hits_bma_2d),
    ]

    # Ilustrasi Nilai Harapan (EV) hipotetis ala Tabel 10.2 Edisi 2.0
    ev_examples = [
        {"format": "2D (baseline 1.00%)", **expected_value_metrics(0.01, 70.0, 0.01)},
        {"format": "3D (baseline 0.10%)", **expected_value_metrics(0.001, 500.0, 0.001)},
        {"format": "4D (baseline 0.01%)", **expected_value_metrics(0.0001, 3000.0, 0.0001)},
    ]

    return FullBacktestReport(
        n_records=n,
        start_index=start_index,
        n_evaluated=m,
        alpha_mix=alpha_mix,
        models=models,
        bma_weight_history=weight_history,
        bma_current_weights={experts[i][0]: round(bma_w[i], 4) for i in range(k_exp)},
        bma_alpha_sensitivity=alpha_sens,
        calibration_bins=calibration_bins,
        strategy_benchmarks_2d=strategy_benchmarks_2d,
        ev_examples=ev_examples,
    )


def run_walk_forward_backtest(
    records: Sequence[DrawRecord],
    start_index: int = 40,
) -> list[BacktestSummary]:
    """Wrapper kompatibel-lama: mengembalikan daftar BacktestSummary dari full suite."""
    return run_full_backtest_suite(records, start_index=start_index).models
