"""Model probabilistik Hierarchical Bayes + Structural Mixture, evaluator live, dan walk-forward backtester."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from .parser import DrawRecord, validate_result
from .stats_math import classify_pattern, shannon_entropy_bits

UNIFORM_BITS_4D = 4.0 * math.log2(10.0)  # 13.287712379549449 bits


@dataclass(frozen=True)
class ModelConfig:
    name: str = "Hier-Pos + Structural + Recency"
    alpha_global: float = 10.0
    m_pos: float | None = 100.0  # None => pooled global (sama untuk 4 posisi)
    m_p01: float = 20.0
    use_structural: bool = True
    decay: float = 0.99  # 1.0 => tanpa peluruhan waktu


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

    def top_4d(self, k: int = 20, predicate: Callable[[int, int, int, int], bool] | None = None) -> list[tuple[str, float, float, list[str]]]:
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


@dataclass
class BacktestSummary:
    model_name: str
    n_evaluated: int
    avg_bits: float
    gain_bits_vs_uniform: float
    cumulative_gain_bits: float
    effective_space: float
    pos_top1: float
    pos_top3: float
    pos_top5: float
    tail2d_top10: float
    tail2d_top25: float
    top4d_100: float
    top4d_500: float
    top4d_1000: float


def fit_forecast(records: Sequence[DrawRecord], config: ModelConfig | None = None) -> ForecastResult:
    """Bangun distribusi probabilitas eksak 10.000 kombinasi 4D untuk periode berikutnya."""
    if config is None:
        config = ModelConfig()
    h = len(records)
    if h == 0:
        raise ValueError("Dataset kosong.")

    # 1. Hitung frekuensi berbobot eksponensial (recency decay)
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

    # 2. Level 1 (Global pooled) & Level 2 (Hierarchical shrinkage per posisi)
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

    # 3. Bangun PMF 10.000 kombinasi 4D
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
        # Tilt AS == KOP (P0 == P1) secara ternormalisasi
        base_p01 = sum(p_pos_raw[0][a] * p_pos_raw[1][a] for a in range(10))
        emp_p01 = (n_p01_w + config.m_p01 * base_p01) / (tot_w + config.m_p01)
        scale_eq = emp_p01 / base_p01 if base_p01 > 0 else 1.0
        scale_neq = (1.0 - emp_p01) / (1.0 - base_p01) if base_p01 < 1.0 else 1.0

        p01 = [[0.0] * 10 for _ in range(10)]
        for a in range(10):
            for b in range(10):
                p01[a][b] = p_pos_raw[0][a] * p_pos_raw[1][b] * (scale_eq if a == b else scale_neq)

        # Bobot campuran ABAB / AAAA
        base_abab = sum(p01[a][b] * p_pos_raw[2][a] * p_pos_raw[3][b] for a in range(10) for b in range(10))
        emp_abab = (n_abab_w + 0.5) / (tot_w + 25.0)
        w_abab = max(0.0, emp_abab - base_abab)

        # Bobot campuran AABB (A != B)
        base_aabb = sum(
            p01[a][a] * p_pos_raw[2][b] * p_pos_raw[3][b]
            for a in range(10)
            for b in range(10)
            if a != b
        )
        emp_aabb = (n_aabb_w + 0.5) / (tot_w + 25.0)
        w_aabb = max(0.0, emp_aabb - base_aabb)

        # Jaga total bobot <= 1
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

    # Normalisasi numerik presisi tinggi
    total_p = sum(probs_4d)
    probs_4d = [p / total_p for p in probs_4d]

    # Hitung marginal eksak dari probs_4d
    pos_probs = [[0.0] * 10 for _ in range(4)]
    head_2d = [0.0] * 100
    tail_2d = [0.0] * 100
    for v, pr in enumerate(probs_4d):
        pos_probs[0][v // 1000] += pr
        pos_probs[1][(v // 100) % 10] += pr
        pos_probs[2][(v // 10) % 10] += pr
        pos_probs[3][v % 10] += pr
        head_2d[v // 100] += pr
        tail_2d[v % 100] += pr

    ent = shannon_entropy_bits(probs_4d)
    last_p = records[-1].periode

    return ForecastResult(
        config=config,
        n_train=h,
        effective_n=tot_w,
        last_periode=last_p,
        next_periode=last_p + 1,
        probs_4d=probs_4d,
        global_probs=p_global,
        pos_probs=pos_probs,
        head_2d_probs=head_2d,
        tail_2d_probs=tail_2d,
        learned_weights=learned_weights,
        entropy_bits=ent,
        effective_space=2.0 ** ent,
        gain_bits_vs_uniform=UNIFORM_BITS_4D - ent,
    )


def evaluate_draw(records_before: Sequence[DrawRecord], new_result: str, config: ModelConfig | None = None) -> DrawEvaluation:
    """Evaluasi 1 angka keluaran baru terhadap prediksi yang dibuat HANYA dari data sebelumnya."""
    clean = validate_result(new_result)
    forecast = fit_forecast(records_before, config=config)

    val = int(clean)
    digits = (int(clean[0]), int(clean[1]), int(clean[2]), int(clean[3]))
    prob_4d = forecast.probs_4d[val]
    rank_4d = 1 + sum(1 for pr in forecast.probs_4d if pr > prob_4d)
    percentile_4d = (rank_4d / 10000.0) * 100.0
    surprise = -math.log2(prob_4d) if prob_4d > 0 else float("inf")
    delta_bits = UNIFORM_BITS_4D - surprise

    pos_details: list[dict[str, object]] = []
    for pos in range(4):
        d = digits[pos]
        pr = forecast.pos_probs[pos][d]
        rk = 1 + sum(1 for x in forecast.pos_probs[pos] if x > pr)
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
    h2_rank = 1 + sum(1 for x in forecast.head_2d_probs if x > h2_prob)
    t2_rank = 1 + sum(1 for x in forecast.tail_2d_probs if x > t2_prob)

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
    )


def _mid_rank(values: Sequence[float], target_idx: int) -> float:
    """Mid-rank 0-indexed yang adil bila ada probabilitas seri (tie-safe)."""
    tv = values[target_idx]
    gt = sum(1 for v in values if v > tv)
    eq = sum(1 for v in values if v == tv)
    return gt + (eq - 1) / 2.0


def run_walk_forward_backtest(
    records: Sequence[DrawRecord],
    start_index: int = 40,
) -> list[BacktestSummary]:
    """Uji walk-forward out-of-sample (train 0..t-1, evaluasi di t) tanpa kebocoran data."""
    n = len(records)
    if n <= start_index + 5:
        start_index = max(10, n // 3)
    m = n - start_index

    # 1. Baseline Uniform Random (eksak secara teoretis)
    results: list[BacktestSummary] = [
        BacktestSummary(
            model_name="1. Uniform Random (teoretis)",
            n_evaluated=m,
            avg_bits=UNIFORM_BITS_4D,
            gain_bits_vs_uniform=0.0,
            cumulative_gain_bits=0.0,
            effective_space=10000.0,
            pos_top1=0.10,
            pos_top3=0.30,
            pos_top5=0.50,
            tail2d_top10=0.10,
            tail2d_top25=0.25,
            top4d_100=0.01,
            top4d_500=0.05,
            top4d_1000=0.10,
        )
    ]

    configs = [
        ModelConfig(name="2. Global Digit Bias (pooled)", m_pos=None, use_structural=False, decay=1.0),
        ModelConfig(name="3. Pooled + Structural", m_pos=None, use_structural=True, decay=1.0),
        ModelConfig(name="4. Hier-Pos(M=100) + Structural", m_pos=100.0, use_structural=True, decay=1.0),
        ModelConfig(name="5. Hier-Pos + Struct + Recency(0.99)", m_pos=100.0, use_structural=True, decay=0.99),
    ]

    for cfg in configs:
        total_bits = 0.0
        t1 = t3 = t5 = 0
        t2_10 = t2_25 = 0
        t4_100 = t4_500 = t4_1000 = 0

        for t in range(start_index, n):
            fc = fit_forecast(records[:t], config=cfg)
            rec = records[t]
            val = rec.val
            p_true = fc.probs_4d[val]
            total_bits += -math.log2(p_true)

            for pos in range(4):
                rk = _mid_rank(fc.pos_probs[pos], rec.digits[pos])
                if rk < 1.0:
                    t1 += 1
                if rk < 3.0:
                    t3 += 1
                if rk < 5.0:
                    t5 += 1

            r2 = _mid_rank(fc.tail_2d_probs, val % 100)
            if r2 < 10.0:
                t2_10 += 1
            if r2 < 25.0:
                t2_25 += 1

            r4 = _mid_rank(fc.probs_4d, val)
            if r4 < 100.0:
                t4_100 += 1
            if r4 < 500.0:
                t4_500 += 1
            if r4 < 1000.0:
                t4_1000 += 1

        avg_b = total_bits / m
        gain = UNIFORM_BITS_4D - avg_b
        results.append(
            BacktestSummary(
                model_name=cfg.name,
                n_evaluated=m,
                avg_bits=avg_b,
                gain_bits_vs_uniform=gain,
                cumulative_gain_bits=gain * m,
                effective_space=2.0 ** avg_b,
                pos_top1=t1 / (4.0 * m),
                pos_top3=t3 / (4.0 * m),
                pos_top5=t5 / (4.0 * m),
                tail2d_top10=t2_10 / m,
                tail2d_top25=t2_25 / m,
                top4d_100=t4_100 / m,
                top4d_500=t4_500 / m,
                top4d_1000=t4_1000 / m,
            )
        )

    return results
