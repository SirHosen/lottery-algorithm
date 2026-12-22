"""Unified research-grade 2D/3D/4D prediction pipeline (standard library).

The baseline model is an explicit recency-weighted Dirichlet posterior per
position. Derived 2D/3D forecasts are exact suffix marginals of the same joint
PMF, never separately trained contradictory rankings.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .model import rank_desc_tiebreak
from .stats_math import (
    Z_95,
    bh_adjust,
    binom_two_sided_p,
    brier_score_multiclass,
    chi2_gof_auto,
    chi2_power,
    cohens_w,
    exact_digit_sum_probs,
    normal_two_sided_p,
    runs_test_binary,
    wilson_interval,
)

FORMATS = (2, 3, 4)


def _utc_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Waktu harus menyertakan zona.")
    return parsed.astimezone(timezone.utc)


def _clean_result(result: str, k: int) -> str:
    text = str(result).strip()
    if k not in FORMATS or len(text) != k or not text.isascii() or not text.isdigit():
        raise ValueError(f"Result harus tepat {k} digit ASCII; nol awal dipertahankan: {result!r}")
    return text


@dataclass(frozen=True)
class ResearchRecord:
    """Documented dataset row from Appendix B; result is always a string."""

    draw_id: str
    draw_datetime: str
    result_string: str
    source: str
    format_k: int
    rules_version: str
    mechanism: str
    collected_at: str
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "result_string", _clean_result(self.result_string, self.format_k))
        for name in ("draw_id", "source", "rules_version", "mechanism"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"Metadata {name} tidak boleh kosong.")
        for name in ("draw_datetime", "collected_at"):
            try:
                _utc_datetime(getattr(self, name))
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"{name} harus ISO-8601 dengan zona waktu.") from exc

    @property
    def digits(self) -> tuple[int, ...]:
        return tuple(int(character) for character in self.result_string)


def validate_research_records(records: Sequence[ResearchRecord]) -> None:
    if not records:
        raise ValueError("Dataset kosong.")
    seen: set[str] = set()
    formats: set[int] = set()
    mechanisms: set[str] = set()
    previous_time: datetime | None = None
    for record in records:
        if record.draw_id in seen:
            raise ValueError(f"draw_id duplikat: {record.draw_id}")
        seen.add(record.draw_id)
        formats.add(record.format_k)
        mechanisms.add(record.mechanism)
        current_time = _utc_datetime(record.draw_datetime)
        if previous_time is not None and current_time < previous_time:
            raise ValueError(f"Records tidak kronologis pada draw_id={record.draw_id}; urutkan berdasarkan waktu aktual.")
        previous_time = current_time
    if len(formats) != 1 or len(mechanisms) != 1:
        raise ValueError("Jangan mencampur format atau mekanisme yang tidak setara dalam satu analisis.")


def group_by_rules_version(records: Sequence[ResearchRecord]) -> dict[str, list[ResearchRecord]]:
    validate_research_records(records)
    groups: dict[str, list[ResearchRecord]] = {}
    for record in records:
        groups.setdefault(record.rules_version, []).append(record)
    return groups


def _parse_format_k(raw: str) -> int:
    match = re.fullmatch(r"([234])[Dd]", raw.strip())
    if not match:
        raise ValueError(f"Format harus '2D', '3D', atau '4D', diterima: {raw!r}")
    return int(match.group(1))


def load_research_csv(path: Path) -> list[ResearchRecord]:
    """Load UTF-8 Appendix-B CSV without coercing result strings to integers."""
    required = ("draw_id", "draw_datetime", "source", "format", "result_string", "rules_version", "mechanism", "collected_at")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Kolom dataset wajib tidak lengkap: {missing}")
        records = [
            ResearchRecord(
                draw_id=row["draw_id"].strip(),
                draw_datetime=row["draw_datetime"].strip(),
                result_string=row["result_string"],
                source=row["source"].strip(),
                format_k=_parse_format_k(row["format"]),
                rules_version=row["rules_version"].strip(),
                mechanism=row["mechanism"].strip(),
                collected_at=row["collected_at"].strip(),
                notes=row.get("notes", "") or "",
            )
            for row in reader
        ]
    ordered = sorted(records, key=lambda record: (_utc_datetime(record.draw_datetime), record.draw_id))
    validate_research_records(ordered)
    return ordered


@dataclass(frozen=True)
class AuditPlan:
    """Hypothesis-first preregistration, saved before confirmation results."""

    format_k: int
    test_names: tuple[str, ...]
    alpha: float = 0.05
    fdr_q: float = 0.05
    direction: str = "two-sided"
    exploration_size: int = 0
    mc_runs: int = 10000
    seed: int = 20261220
    correction: str = "BH"

    @classmethod
    def for_format(cls, k: int, exploration_size: int = 0, mc_runs: int = 10000) -> "AuditPlan":
        if k not in FORMATS or exploration_size < 0 or mc_runs <= 0:
            raise ValueError("format_k 2..4, exploration_size>=0, mc_runs>0 diperlukan.")
        names = tuple([f"Digit posisi {pos + 1}" for pos in range(k)] + [
            "Digit gabungan", "Jenis pola digit", "Banyak digit ganjil",
            "Distribusi jumlah digit", "Independensi lag-1 digit terakhir",
            "Runs besar/kecil digit terakhir",
        ])
        return cls(format_k=k, test_names=names, exploration_size=exploration_size, mc_runs=mc_runs)

    def plan_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump({"plan": asdict(self), "plan_hash": self.plan_hash()}, handle, indent=2, sort_keys=True)
            handle.write("\n")


def at_least_once_probability(p: float, n: int) -> float:
    if not 0.0 <= p <= 1.0 or n < 0:
        raise ValueError("Diperlukan 0<=p<=1 dan n>=0.")
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0 if n else 0.0
    return -math.expm1(n * math.log1p(-p))


def geometric_median(p: float) -> int:
    if not 0.0 < p <= 1.0:
        raise ValueError("Peluang harus dalam (0,1].")
    if p == 1.0:
        return 1
    return math.ceil(math.log(0.5) / math.log1p(-p))


def monte_carlo_replications(p: float, epsilon: float, z: float = 1.96) -> int:
    if not 0.0 < p < 1.0 or epsilon <= 0.0 or z <= 0.0:
        raise ValueError("Diperlukan 0<p<1, epsilon>0, z>0.")
    return math.ceil(p * (1.0 - p) * (z / epsilon) ** 2 - 1e-12)


def rejection_sample_digits(values: Iterable[int], bits: int = 8) -> list[int]:
    """Map raw integers to digits after rejecting the modulo-biased upper tail."""
    if bits <= 0:
        raise ValueError("bits harus positif.")
    limit = 1 << bits
    acceptance = limit - (limit % 10)
    accepted: list[int] = []
    for value in values:
        if not 0 <= value < limit:
            raise ValueError(f"Input {value} di luar rentang {bits}-bit 0..{limit - 1}.")
        if value < acceptance:
            accepted.append(value % 10)
    return accepted


def exact_sum_tail(k: int, threshold: int) -> float:
    if k not in FORMATS or threshold < 0 or threshold > 9 * k:
        raise ValueError("Format atau batas jumlah digit tidak valid.")
    return sum(exact_digit_sum_probs(k)[threshold:])


@dataclass(frozen=True)
class ForecastScore:
    log_loss_bits: float
    delta_bits_vs_uniform: float
    brier_pos_avg: float


@dataclass
class ForecastDistribution:
    format_k: int
    probs: list[float]
    pos_probs: list[list[float]]
    model_name: str
    n_space: int = 0

    def __post_init__(self) -> None:
        expected = 10 ** self.format_k
        if self.format_k not in FORMATS or len(self.probs) != expected:
            raise ValueError("Panjang ruang probabilitas tidak sesuai format.")
        self.n_space = expected
        if any(p < 0 or not math.isfinite(p) for p in self.probs) or not math.isclose(sum(self.probs), 1.0, abs_tol=1e-10):
            raise ValueError("Distribusi harus non-negatif dan berjumlah satu.")
        if len(self.pos_probs) != self.format_k or any(len(row) != 10 for row in self.pos_probs):
            raise ValueError("Marginal posisi tidak sesuai format.")

    def probability(self, result: str) -> float:
        return self.probs[int(_clean_result(result, self.format_k))]

    def top_strings(self, k: int) -> list[str]:
        if not 0 <= k <= self.n_space:
            raise ValueError("k harus berada dalam ruang prediksi.")
        ordered = sorted(range(self.n_space), key=lambda value: (-self.probs[value], value))
        return [f"{value:0{self.format_k}d}" for value in ordered[:k]]

    def baseline_top_k(self, k: int) -> float:
        if not 0 <= k <= self.n_space:
            raise ValueError("k harus berada dalam ruang prediksi.")
        return k / self.n_space

    def top_k_hit(self, result: str, k: int) -> bool:
        target = int(_clean_result(result, self.format_k))
        if not 0 <= k <= self.n_space:
            raise ValueError("k harus berada dalam ruang prediksi.")
        return rank_desc_tiebreak(self.probs, target) <= k

    def score(self, result: str) -> ForecastScore:
        text = _clean_result(result, self.format_k)
        probability = self.probability(text)
        if probability <= 0:
            raise ValueError("Log loss tidak terhingga untuk probabilitas nol.")
        loss = -math.log2(probability)
        baseline = self.format_k * math.log2(10.0)
        briers = [brier_score_multiclass(self.pos_probs[pos], int(text[pos])) for pos in range(self.format_k)]
        return ForecastScore(loss, baseline - loss, sum(briers) / self.format_k)


def _single_rules_version(records: Sequence[ResearchRecord]) -> None:
    if len(group_by_rules_version(records)) != 1:
        raise ValueError("Pisahkan analisis/prediksi untuk setiap rules_version; jangan mencampurnya.")


def fit_posterior_forecast(records: Sequence[ResearchRecord], decay: float = 1.0, alpha0: float = 1.0) -> ForecastDistribution:
    """Dirichlet posterior predictive per position, using only supplied history."""
    _single_rules_version(records)
    if not 0.0 < decay <= 1.0 or alpha0 <= 0.0:
        raise ValueError("Diperlukan 0<decay<=1 dan alpha0>0.")
    k = records[0].format_k
    counts = [[0.0] * 10 for _ in range(k)]
    total_weight = 0.0
    for age, record in enumerate(reversed(records)):
        weight = decay ** age
        total_weight += weight
        for pos, digit in enumerate(record.digits):
            counts[pos][digit] += weight
    pos_probs = [[(counts[pos][digit] + alpha0) / (total_weight + 10.0 * alpha0) for digit in range(10)] for pos in range(k)]
    probs: list[float] = []
    for value in range(10 ** k):
        digits = f"{value:0{k}d}"
        probability = 1.0
        for pos, char in enumerate(digits):
            probability *= pos_probs[pos][int(char)]
        probs.append(probability)
    normalizer = sum(probs)
    probs = [probability / normalizer for probability in probs]
    return ForecastDistribution(k, probs, pos_probs, f"Dirichlet-Pos(decay={decay:g}, alpha0={alpha0:g})")


def _suffix_marginal(forecast: ForecastDistribution, k: int) -> ForecastDistribution:
    if not 2 <= k <= forecast.format_k:
        raise ValueError("Marginal hanya tersedia pada 2D/3D/4D yang valid.")
    if k == forecast.format_k:
        return forecast
    offset = forecast.format_k - k
    probs = [0.0] * (10 ** k)
    for value, probability in enumerate(forecast.probs):
        suffix = int(f"{value:0{forecast.format_k}d}"[offset:])
        probs[suffix] += probability
    return ForecastDistribution(k, probs, forecast.pos_probs[offset:], f"{forecast.model_name} | suffix {k}D")


def predict_all_formats(records: Sequence[ResearchRecord], decay: float = 1.0) -> dict[int, ForecastDistribution]:
    """Fit once and derive all shorter formats from the same joint distribution."""
    full = fit_posterior_forecast(records, decay=decay)
    return {k: _suffix_marginal(full, k) for k in range(2, full.format_k + 1)}


def walk_forward_topk(
    draws: Sequence[int], predictor: Callable[[Sequence[int]], Sequence[int]],
    k_top: int, start: int, n_space: int,
) -> dict[str, Any]:
    """Appendix-D past-only top-k with Wilson CI and baseline z-test."""
    if n_space <= 0 or not 1 <= k_top <= n_space or start < 1 or start >= len(draws):
        raise ValueError("Perlu 0<start<len(draws), 1<=k_top<=n_space.")
    hits = 0
    trials = 0
    for t in range(start, len(draws)):
        history = draws[:t]
        guesses = list(predictor(history)[:k_top])
        if len(guesses) != k_top or len(set(guesses)) != k_top or any(not 0 <= guess < n_space for guess in guesses):
            raise ValueError("Predictor harus mengembalikan tepat k_top hasil unik yang valid.")
        if draws[t] in guesses:
            hits += 1
        trials += 1
    base = k_top / n_space
    rate = hits / trials
    lo, hi = wilson_interval(hits, trials, Z_95)
    se = math.sqrt(trials * base * (1.0 - base))
    z = (hits - trials * base) / se if se > 0 else 0.0
    return {
        "hits": hits, "trials": trials, "rate": rate, "baseline": base,
        "z": z, "p_two_sided": normal_two_sided_p(z), "ci95": (lo, hi),
        "protocol": "predictor(draws[:t]); no current/future draw supplied",
    }


def _model_walk_forward(records: Sequence[ResearchRecord], decay: float) -> dict[str, Any]:
    if len(records) < 2:
        return {"status": "insufficient_history", "trials": 0}
    start = max(1, len(records) // 2)
    losses: list[float] = []
    briers: list[float] = []
    hits = 0
    k_top = min(10, 10 ** records[0].format_k)
    for t in range(start, len(records)):
        forecast = fit_posterior_forecast(records[:t], decay=decay)
        actual = records[t].result_string
        score = forecast.score(actual)
        losses.append(score.log_loss_bits)
        briers.append(score.brier_pos_avg)
        if forecast.top_k_hit(actual, k_top):
            hits += 1
    trials = len(losses)
    mean_loss = sum(losses) / trials
    return {
        "status": "computed", "start_index": start, "trials": trials,
        "avg_log_loss_bits": mean_loss,
        "baseline_log_loss_bits": records[0].format_k * math.log2(10.0),
        "gain_bits_vs_uniform": records[0].format_k * math.log2(10.0) - mean_loss,
        "brier_pos_avg": sum(briers) / trials,
        "top_k": k_top, "hits": hits, "hit_rate": hits / trials,
        "hit_ci95": wilson_interval(hits, trials),
        "selection": "fixed preregistered decay; no final-test tuning",
    }


def _confirmation_backtest(
    exploration: Sequence[ResearchRecord], confirmation: Sequence[ResearchRecord], decay: float,
) -> dict[str, Any]:
    """Freeze training history, score untouched confirmation rows in chronological order."""
    forecast = fit_posterior_forecast(exploration, decay=decay)
    losses: list[float] = []
    briers: list[float] = []
    hits = 0
    k_top = min(10, 10 ** exploration[0].format_k)
    for record in confirmation:
        score = forecast.score(record.result_string)
        losses.append(score.log_loss_bits)
        briers.append(score.brier_pos_avg)
        if forecast.top_k_hit(record.result_string, k_top):
            hits += 1
    trials = len(losses)
    mean_loss = sum(losses) / trials
    baseline = exploration[0].format_k * math.log2(10.0)
    return {
        "status": "computed", "protocol": "frozen_exploration_only",
        "start_index": len(exploration), "trials": trials,
        "avg_log_loss_bits": mean_loss, "baseline_log_loss_bits": baseline,
        "gain_bits_vs_uniform": baseline - mean_loss,
        "brier_pos_avg": sum(briers) / trials,
        "top_k": k_top, "hits": hits, "hit_rate": hits / trials,
        "hit_ci95": wilson_interval(hits, trials),
        "selection": "fixed preregistered decay; no confirmation tuning",
    }


def _audit(records: Sequence[ResearchRecord], plan: AuditPlan) -> dict[str, Any]:
    k = records[0].format_k
    tests: list[tuple[str, float]] = []
    details: list[dict[str, Any]] = []
    unavailable: list[str] = []

    for pos in range(k):
        counts = Counter(record.digits[pos] for record in records)
        result = chi2_gof_auto([counts[d] for d in range(10)], [0.1] * 10, mc_runs=plan.mc_runs, seed=plan.seed + pos)
        tests.append((f"Digit posisi {pos + 1}", float(result["p_value"])))
        details.append({"name": f"Digit posisi {pos + 1}", **result})
    flat_counts = Counter(digit for record in records for digit in record.digits)
    result = chi2_gof_auto([flat_counts[d] for d in range(10)], [0.1] * 10, mc_runs=plan.mc_runs, seed=plan.seed + 100)
    tests.append(("Digit gabungan", float(result["p_value"])))
    details.append({"name": "Digit gabungan", **result})

    parity = Counter(sum(digit % 2 for digit in record.digits) for record in records)
    parity_probs = [math.comb(k, i) / (2 ** k) for i in range(k + 1)]
    result = chi2_gof_auto([parity[i] for i in range(k + 1)], parity_probs, mc_runs=plan.mc_runs, seed=plan.seed + 200)
    tests.append(("Banyak digit ganjil", float(result["p_value"])))
    details.append({"name": "Banyak digit ganjil", **result})

    sum_probs = exact_digit_sum_probs(k)
    bins = [(0, 9), (10, 13), (14, 17), (18, 21), (22, 25), (26, 36)] if k == 4 else [(s, s) for s in range(9 * k + 1)]
    sum_obs = [sum(1 for r in records if low <= sum(r.digits) <= high) for low, high in bins]
    sum_pr = [sum(sum_probs[s] for s in range(low, high + 1)) for low, high in bins]
    result = chi2_gof_auto(sum_obs, sum_pr, mc_runs=plan.mc_runs, seed=plan.seed + 300)
    tests.append(("Distribusi jumlah digit", float(result["p_value"])))
    details.append({"name": "Distribusi jumlah digit", **result})

    any_repeat = sum(1 for r in records if len(set(r.digits)) < k)
    repeat_pr = 1.0 - (math.prod(range(10 - k + 1, 11)) / (10 ** k))
    p_repeat = binom_two_sided_p(any_repeat, len(records), repeat_pr)
    tests.append(("Jenis pola digit", p_repeat))
    details.append({"name": "Jenis pola digit", "observed": any_repeat, "p_value": p_repeat, "method": "exact_binomial_two_sided"})

    bits = [1 if record.digits[-1] >= 5 else 0 for record in records]
    _, _, _, runs_z, runs_p = runs_test_binary(bits)
    if 0 < sum(bits) < len(bits):
        tests.append(("Runs besar/kecil digit terakhir", runs_p))
        details.append({"name": "Runs besar/kecil digit terakhir", "z": runs_z, "p_value": runs_p, "estimable": True})
    else:
        unavailable.append("Runs besar/kecil digit terakhir")
        details.append({"name": "Runs besar/kecil digit terakhir", "estimable": False})

    import random
    from .stats_math import chi2_contingency
    sequence = [record.digits[-1] for record in records]
    observed_table = [[0] * 10 for _ in range(10)]
    for i in range(1, len(sequence)):
        observed_table[sequence[i - 1]][sequence[i]] += 1
    observed_stat, _, _ = chi2_contingency(observed_table)
    shuffled = list(sequence)
    rng = random.Random(plan.seed + 400)
    exceed = 0
    for _ in range(plan.mc_runs):
        rng.shuffle(shuffled)
        table = [[0] * 10 for _ in range(10)]
        for i in range(1, len(shuffled)):
            table[shuffled[i - 1]][shuffled[i]] += 1
        stat, _, _ = chi2_contingency(table)
        if stat >= observed_stat - 1e-12:
            exceed += 1
    transition_p = (exceed + 1) / (plan.mc_runs + 1)
    tests.append(("Independensi lag-1 digit terakhir", transition_p))
    details.append({"name": "Independensi lag-1 digit terakhir", "statistic": observed_stat, "p_value": transition_p, "mc_runs": plan.mc_runs, "mc_se": math.sqrt(transition_p * (1 - transition_p) / plan.mc_runs)})

    from .stats_math import bonferroni_adjust, holm_adjust
    raw = [p for _, p in tests]
    adjusted_bh = bh_adjust(raw)
    return {
        "plan_hash": plan.plan_hash(), "family_m": len(tests),
        "results": details, "not_estimable": unavailable,
        "p_bonferroni": bonferroni_adjust(raw), "p_holm": holm_adjust(raw), "p_bh": adjusted_bh,
        "rejected_bh": [name for (name, _), adjusted in zip(tests, adjusted_bh) if adjusted < plan.fdr_q],
        "seed": plan.seed,
    }


@dataclass
class ResearchPipeline:
    records: Sequence[ResearchRecord]
    plan: AuditPlan | None = None
    decay: float = 1.0

    def run(self) -> dict[str, Any]:
        _single_rules_version(self.records)
        plan = self.plan or AuditPlan.for_format(self.records[0].format_k)
        if plan.format_k != self.records[0].format_k:
            raise ValueError("AuditPlan tidak cocok dengan format dataset.")
        forecast_records = list(self.records)
        confirmation_records: list[ResearchRecord] = []
        if plan.exploration_size:
            if plan.exploration_size <= 0 or plan.exploration_size >= len(self.records):
                raise ValueError("exploration_size harus >0 dan <jumlah record agar ada data eksplorasi dan konfirmasi.")
            forecast_records = list(self.records[:plan.exploration_size])
            confirmation_records = list(self.records[plan.exploration_size:])
        audit_records = confirmation_records or list(self.records)
        # Forecast untuk simulasi konfirmasi dibekukan pada bagian eksplorasi;
        # ia tidak boleh menyerap outcome konfirmasi secara retrospektif.
        forecasts = predict_all_formats(forecast_records, decay=self.decay)
        audit = _audit(audit_records, plan)
        backtest = (
            _confirmation_backtest(forecast_records, confirmation_records, decay=self.decay)
            if confirmation_records else _model_walk_forward(self.records, decay=self.decay)
        )
        power_rows = []
        for p1 in (0.13, 0.12, 0.11):
            q = (1.0 - p1) / 9.0
            w = cohens_w([p1] + [q] * 9, [0.1] * 10)
            power_rows.append({"p1": p1, "w": w, "power_at_n": chi2_power(w, len(audit_records), df=9)})
        raw_manifest = json.dumps([asdict(record) for record in self.records], sort_keys=True, separators=(",", ":")).encode("utf-8")
        metadata = {
            "n_records": len(self.records), "n_exploration": len(forecast_records),
            "n_confirmation": len(confirmation_records), "source": self.records[0].source,
            "rules_version": self.records[0].rules_version, "mechanism": self.records[0].mechanism,
            "forecast_scope": "frozen exploration only" if confirmation_records else "full history (exploratory; no untouched holdout)",
        }
        report = {
            "sections": {
                "objective": {"format": self.records[0].format_k, "null": "uniform; positions and draws independent; rules stable"},
                "metadata": metadata,
                "hypotheses": {"names": list(plan.test_names), "alpha": plan.alpha, "fdr_q": plan.fdr_q, "direction": plan.direction},
                "multiple_testing": audit,
                "power": {"scenarios": power_rows, "note": "Tidak signifikan bukan bukti tidak ada bias; bandingkan MDE/daya."},
                "walk_forward": backtest,
                "limitations": {"exploration_size": plan.exploration_size, "confirmation_size": len(confirmation_records), "status": "untouched confirmation held out" if confirmation_records else "exploratory only; no untouched confirmation", "estimation": "Replikasi pada periode/sumber independen diperlukan sebelum klaim kausal atau prediktif."},
                "reproducibility": {"dataset_sha256": hashlib.sha256(raw_manifest).hexdigest(), "plan_hash": plan.plan_hash(), "seed": plan.seed, "python": platform.python_version(), "decay": self.decay},
            },
            "warnings": ["no_guaranteed_prediction", "historical_pattern_is_not_predictive_proof", "gambling_is_not_an_investment_strategy"] + ([] if confirmation_records else ["no_untouched_confirmation_holdout"]),
        }
        return {"forecast": forecasts, "audit": audit, "backtest": backtest, "report": report}
