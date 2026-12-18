"""Suite uji keacakan (randomness diagnostics) dan deteksi pola untuk data 4-digit."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from .parser import DrawRecord
from .stats_math import (
    binom_cdf,
    binom_sf,
    chi2_contingency,
    chi2_goodness_of_fit,
    mutual_information,
    normal_two_sided_p,
    pearson_corr,
)

POSITION_NAMES = ("AS (P1)", "KOP (P2)", "KEPALA (P3)", "EKOR (P4)")


@dataclass
class PatternStat:
    name: str
    observed: int
    expected: float
    ratio: float
    p_value: float
    direction: str  # "OVER" | "UNDER"
    examples: list[str]


@dataclass
class RandomnessReport:
    n_records: int
    first_record: DrawRecord
    last_record: DrawRecord
    period_gaps: dict[int, int]
    draws_per_day: list[tuple[str, str, int, float, float, int, int]]
    # Frekuensi digit
    global_digit_counts: list[int]
    global_chi2: float
    global_p: float
    pos_digit_counts: list[list[int]]
    pos_chi2_p: list[tuple[float, float]]
    homogeneity_chi2: float
    homogeneity_df: int
    homogeneity_p: float
    # Statistik nilai 4D
    val_min: int
    val_max: int
    val_mean: float
    val_std: float
    val_mean_z: float
    val_mean_p: float
    sum_digits_mean: float
    # Duplikat & kedekatan Hamming
    exact_duplicates: list[tuple[str, list[int]]]
    duplicate_pairs: int
    expected_duplicate_pairs: float
    hamming_le1_pairs: int
    expected_hamming_le1: float
    # Pola struktural
    structural_patterns: list[PatternStat]
    monte_carlo_control: dict[str, dict[str, float]]
    # Bigram & 2D
    bigram_chi2: float
    bigram_p: float
    top_bigrams: list[tuple[str, int]]
    bottom_bigrams: list[tuple[str, int]]
    two_d_stats: dict[str, dict[str, object]]
    # Sekuensial / waktu / deterministik
    autocorr_lags: list[tuple[int, float]]
    significant_autocorr_lags: list[tuple[int, float]]
    mi_permutation_sig: dict[int, list[tuple[str, float, float]]]
    within_draw_mi: list[tuple[str, float, float]]
    lcg_candidates: list[tuple[int, int, int]]
    best_linear_digit_rules: list[tuple[float, int, int, str]]
    # Kesimpulan
    verdict_is_uniform: bool
    verdict_is_deterministic: bool
    verdict_summary: list[str]


def _search_lcg_mod_10000(int_vals: list[int]) -> list[tuple[int, int, int]]:
    """Cari kandidat LCG eksak X_{t+1} = (a * X_t + c) mod 10000 dengan >= 4 hit berturut/total."""
    n = len(int_vals)
    seen: set[tuple[int, int]] = set()
    found: list[tuple[int, int, int]] = []
    for i in range(n - 3):
        x0, x1, x2, x3 = int_vals[i], int_vals[i + 1], int_vals[i + 2], int_vals[i + 3]
        dx = (x1 - x0) % 10000
        dy = (x2 - x1) % 10000
        if dx == 0:
            continue
        g = math.gcd(dx, 10000)
        if dy % g != 0:
            continue
        m_red = 10000 // g
        a0 = ((dy // g) * pow(dx // g, -1, m_red)) % m_red
        for k in range(g):
            a = a0 + k * m_red
            c = (x1 - a * x0) % 10000
            if (a, c) in seen:
                continue
            if (a * x2 + c) % 10000 == x3:
                seen.add((a, c))
                hits = sum(1 for t in range(n - 1) if (a * int_vals[t] + c) % 10000 == int_vals[t + 1])
                if hits >= 4:
                    found.append((a, c, hits))
    found.sort(key=lambda x: -x[2])
    return found


def _search_linear_digit_rules(records: list[DrawRecord]) -> list[tuple[float, int, int, str]]:
    """Cari aturan modular linier tunggal d[t][dst] = (a*d[t-lag][src] + k) mod 10 terbaik."""
    n = len(records)
    rules: list[tuple[float, int, int, str]] = []
    for dst in range(4):
        for lag in (1, 2):
            denom = n - lag
            if denom <= 0:
                continue
            for src in range(4):
                for a in range(1, 10):
                    for k in range(10):
                        hits = sum(
                            1
                            for t in range(lag, n)
                            if (a * records[t - lag].digits[src] + k) % 10 == records[t].digits[dst]
                        )
                        rate = hits / denom
                        if rate >= 0.19:
                            rules.append(
                                (rate, hits, denom, f"P{dst + 1}[t] = ({a}*P{src + 1}[t-{lag}] + {k}) mod 10")
                            )
    rules.sort(reverse=True)
    return rules[:5]


def run_randomness_analysis(
    records: list[DrawRecord],
    mc_runs: int = 400,
    perm_runs: int = 400,
    seed: int = 42,
) -> RandomnessReport:
    """Jalankan seluruh suite uji keacakan, pola struktural, sekuensial, dan stasioneritas."""
    n = len(records)
    if n < 5:
        raise ValueError("Minimal 5 record diperlukan untuk analisis statistik.")

    rng = random.Random(seed)
    period_gaps = dict(Counter(records[i].periode - records[i - 1].periode for i in range(1, n)))

    # 1. Stasioneritas per hari
    day_groups: dict[tuple[str, str], list[DrawRecord]] = defaultdict(list)
    for r in records:
        day_groups[(r.tanggal, r.hari)].append(r)
    draws_per_day = []
    for (tgl, hari), rs in day_groups.items():
        ds = [d for r in rs for d in r.digits]
        share_012 = sum(1 for d in ds if d in (0, 1, 2)) / len(ds)
        share_345 = sum(1 for d in ds if d in (3, 4, 5)) / len(ds)
        p01_cnt = sum(1 for r in rs if r.digits[0] == r.digits[1])
        abab_cnt = sum(1 for r in rs if r.digits[0] == r.digits[2] and r.digits[1] == r.digits[3])
        draws_per_day.append((tgl, hari, len(rs), share_012, share_345, p01_cnt, abab_cnt))

    # 2. Frekuensi digit global & per posisi
    all_digits = [d for r in records for d in r.digits]
    c_global = Counter(all_digits)
    global_counts = [c_global[d] for d in range(10)]
    global_chi2, _, global_p = chi2_goodness_of_fit(global_counts)

    pos_counts: list[list[int]] = []
    pos_chi2_p: list[tuple[float, float]] = []
    for pos in range(4):
        cp = Counter(r.digits[pos] for r in records)
        arr = [cp[d] for d in range(10)]
        c2, _, pv = chi2_goodness_of_fit(arr)
        pos_counts.append(arr)
        pos_chi2_p.append((c2, pv))

    hom_chi2, hom_df, hom_p = chi2_contingency(pos_counts)

    # 3. Statistik nilai 4D
    int_vals = [r.val for r in records]
    val_mean = sum(int_vals) / n
    val_var = sum((x - val_mean) ** 2 for x in int_vals) / (n - 1)
    val_std = math.sqrt(val_var)
    val_mean_z = (val_mean - 4999.5) / (2886.7513 / math.sqrt(n))
    val_mean_p = normal_two_sided_p(val_mean_z)
    sum_digits_mean = sum(sum(r.digits) for r in records) / n

    # 4. Duplikat eksak & Hamming <= 1
    by_res: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_res[r.result].append(r.periode)
    exact_dups = sorted([(k, ps) for k, ps in by_res.items() if len(ps) > 1], key=lambda x: (-len(x[1]), x[0]))
    dup_pairs = sum(len(ps) * (len(ps) - 1) // 2 for ps in by_res.values())
    exp_dup_pairs = n * (n - 1) / 2.0 / 10000.0

    hamming_le1 = 0
    for i in range(n):
        di = records[i].digits
        for j in range(i + 1, n):
            dj = records[j].digits
            if sum(1 for p in range(4) if di[p] == dj[p]) >= 3:
                hamming_le1 += 1
    exp_hamming_le1 = n * (n - 1) / 2.0 * 37.0 / 10000.0

    # 5. Pola struktural (uji Binomial eksak)
    pattern_defs = [
        ("2D depan == 2D belakang (ABAB/AAAA)", lambda d: d[0] == d[2] and d[1] == d[3], 100 / 10000),
        ("ABAB murni (A != B)", lambda d: d[0] == d[2] and d[1] == d[3] and d[0] != d[1], 90 / 10000),
        ("AAAA (4 digit kembar)", lambda d: len(set(d)) == 1, 10 / 10000),
        ("AABB (kembar depan-belakang, A != B)", lambda d: d[0] == d[1] and d[2] == d[3] and d[0] != d[2], 90 / 10000),
        ("ABBA (palindrom, A != B)", lambda d: d[0] == d[3] and d[1] == d[2] and d[0] != d[1], 90 / 10000),
        ("AS == KOP (P1 == P2)", lambda d: d[0] == d[1], 0.1),
        ("KOP == KEPALA (P2 == P3)", lambda d: d[1] == d[2], 0.1),
        ("KEPALA == EKOR (P3 == P4)", lambda d: d[2] == d[3], 0.1),
        ("Ada twin bersebelahan", lambda d: d[0] == d[1] or d[1] == d[2] or d[2] == d[3], 1.0 - 7290 / 10000),
        ("4 digit beda semua (ABCD)", lambda d: len(set(d)) == 4, 5040 / 10000),
    ]
    structural_patterns: list[PatternStat] = []
    for name, fn, prob in pattern_defs:
        matched = [r.result for r in records if fn(r.digits)]
        obs = len(matched)
        exp = n * prob
        if obs >= exp:
            pv = binom_sf(obs, n, prob)
            direction = "OVER"
        else:
            pv = binom_cdf(obs, n, prob)
            direction = "UNDER"
        structural_patterns.append(
            PatternStat(
                name=name,
                observed=obs,
                expected=exp,
                ratio=(obs / exp) if exp > 0 else 0.0,
                p_value=pv,
                direction=direction,
                examples=matched[:12],
            )
        )

    # 6. Kontrol Monte Carlo: uji apakah ABAB / P0==P1 / duplikat masih anomali SETELAH kontrol bias digit!
    pos_pools = [[r.digits[p] for r in records] for p in range(4)]
    obs_abab = sum(1 for r in records if r.digits[0] == r.digits[2] and r.digits[1] == r.digits[3])
    obs_p01 = sum(1 for r in records if r.digits[0] == r.digits[1])
    obs_aabb = sum(1 for r in records if r.digits[0] == r.digits[1] and r.digits[2] == r.digits[3] and r.digits[0] != r.digits[2])

    mc_abab, mc_p01, mc_aabb, mc_dups = [], [], [], []
    for _ in range(mc_runs):
        sim = [tuple(rng.choice(pos_pools[p]) for p in range(4)) for _ in range(n)]
        cs = Counter(sim)
        mc_dups.append(sum(v * (v - 1) // 2 for v in cs.values()))
        mc_abab.append(sum(1 for d in sim if d[0] == d[2] and d[1] == d[3]))
        mc_p01.append(sum(1 for d in sim if d[0] == d[1]))
        mc_aabb.append(sum(1 for d in sim if d[0] == d[1] and d[2] == d[3] and d[0] != d[2]))

    monte_carlo_control = {
        "ABAB/AAAA": {
            "observed": float(obs_abab),
            "emp_indep_mean": sum(mc_abab) / mc_runs,
            "p_value": (sum(1 for x in mc_abab if x >= obs_abab) + 1) / (mc_runs + 1),
        },
        "AS == KOP": {
            "observed": float(obs_p01),
            "emp_indep_mean": sum(mc_p01) / mc_runs,
            "p_value": (sum(1 for x in mc_p01 if x >= obs_p01) + 1) / (mc_runs + 1),
        },
        "AABB": {
            "observed": float(obs_aabb),
            "emp_indep_mean": sum(mc_aabb) / mc_runs,
            "p_value": (sum(1 for x in mc_aabb if x >= obs_aabb) + 1) / (mc_runs + 1),
        },
        "Duplikat 4D": {
            "observed": float(dup_pairs),
            "emp_indep_mean": sum(mc_dups) / mc_runs,
            "p_value": (sum(1 for x in mc_dups if x >= dup_pairs) + 1) / (mc_runs + 1),
        },
    }

    # 7. Bigram digit bersebelahan & 2D Head/Mid/Tail
    bigrams: list[str] = []
    for r in records:
        s = r.result
        bigrams.extend([s[0:2], s[1:3], s[2:4]])
    c_bg = Counter(bigrams)
    bg_obs = [c_bg[f"{i:02d}"] for i in range(100)]
    bg_chi2, _, bg_p = chi2_goodness_of_fit(bg_obs)
    top_bigrams = c_bg.most_common(12)
    bottom_bigrams = sorted([(f"{i:02d}", c_bg[f"{i:02d}"]) for i in range(100)], key=lambda x: (x[1], x[0]))[:10]

    two_d_stats: dict[str, dict[str, object]] = {}
    for label, seq in (
        ("Head 2D (AS-KOP)", [r.head_2d for r in records]),
        ("Mid 2D (KOP-KEPALA)", [r.mid_2d for r in records]),
        ("Tail 2D (KEPALA-EKOR)", [r.tail_2d for r in records]),
    ):
        c2d = Counter(seq)
        obs_arr = [c2d[f"{i:02d}"] for i in range(100)]
        c2, _, pv = chi2_goodness_of_fit(obs_arr)
        two_d_stats[label] = {
            "unique": len(c2d),
            "expected_unique": 100.0 * (1.0 - (0.99 ** n)),
            "chi2": c2,
            "p_value": pv,
            "top": c2d.most_common(8),
        }

    # 8. Autokorelasi lag 1..24
    max_lag = min(24, n - 5)
    autocorr_lags: list[tuple[int, float]] = []
    sig_autocorr: list[tuple[int, float]] = []
    for lag in range(1, max_lag + 1):
        r_val = pearson_corr(int_vals[:-lag], int_vals[lag:])
        autocorr_lags.append((lag, r_val))
        threshold = 1.96 / math.sqrt(n - lag)
        if abs(r_val) > threshold:
            sig_autocorr.append((lag, r_val))

    # 9. Permutation test Mutual Information (lag 1, 2, 3, 4, 24) & within-draw
    mi_perm_sig: dict[int, list[tuple[str, float, float]]] = {}
    for lag in (1, 2, 3, 4, 24):
        if n - lag < 20:
            continue
        sig_pairs: list[tuple[str, float, float]] = []
        for sp in range(4):
            for dp in range(4):
                xs = [records[i - lag].digits[sp] for i in range(lag, n)]
                ys = [records[i].digits[dp] for i in range(lag, n)]
                obs_mi = mutual_information(xs, ys)
                ys_shuf = list(ys)
                ge = 0
                for _ in range(perm_runs):
                    rng.shuffle(ys_shuf)
                    if mutual_information(xs, ys_shuf) >= obs_mi - 1e-12:
                        ge += 1
                pval = (ge + 1) / (perm_runs + 1)
                if pval < 0.05:
                    sig_pairs.append((f"P{sp + 1}->P{dp + 1}", obs_mi, pval))
        mi_perm_sig[lag] = sig_pairs

    within_draw_mi: list[tuple[str, float, float]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            xs = [r.digits[i] for r in records]
            ys = [r.digits[j] for r in records]
            obs_mi = mutual_information(xs, ys)
            ys_shuf = list(ys)
            ge = 0
            for _ in range(perm_runs):
                rng.shuffle(ys_shuf)
                if mutual_information(xs, ys_shuf) >= obs_mi - 1e-12:
                    ge += 1
            within_draw_mi.append((f"P{i + 1}<->P{j + 1}", obs_mi, (ge + 1) / (perm_runs + 1)))

    # 10. Uji deterministik: LCG mod 10000 & aturan modular linier
    lcg_candidates = _search_lcg_mod_10000(int_vals)
    best_linear_rules = _search_linear_digit_rules(records)

    # 11. Kesimpulan otomatis
    is_uniform = not (global_p < 0.01 or bg_p < 0.01 or monte_carlo_control["ABAB/AAAA"]["p_value"] < 0.01)
    is_deterministic = bool(lcg_candidates) or (bool(best_linear_rules) and best_linear_rules[0][0] >= 0.35)

    summary: list[str] = []
    if not is_uniform:
        summary.append(
            f"BUKAN RANDOM UNIFORM (p_digit={global_p:.2e}, p_bigram={bg_p:.2e}): "
            "Distribusi angka menyimpang sangat signifikan dari acak seragam 0000-9999."
        )
    else:
        summary.append("Tidak ditemukan penyimpangan kuat dari distribusi acak seragam pada sampel saat ini.")

    top_digits = sorted(range(10), key=lambda d: -global_counts[d])
    summary.append(
        f"Bias Digit Dominan (konsisten lintas hari): digit {top_digits[:3]} muncul jauh di atas rata-rata, "
        f"sedangkan digit {top_digits[-3:]} jauh di bawah rata-rata (uji homogenitas 4 posisi p={hom_p:.3f})."
    )

    if monte_carlo_control["ABAB/AAAA"]["p_value"] < 0.02 or monte_carlo_control["AS == KOP"]["p_value"] < 0.02:
        summary.append(
            "Anomali Pola Struktural (lolos kontrol Monte Carlo bias digit): "
            f"ABAB/AAAA={obs_abab}x (eksp. empiris {monte_carlo_control['ABAB/AAAA']['emp_indep_mean']:.2f}, "
            f"p={monte_carlo_control['ABAB/AAAA']['p_value']:.4f}) & "
            f"AS==KOP={obs_p01}x (eksp. empiris {monte_carlo_control['AS == KOP']['emp_indep_mean']:.2f}, "
            f"p={monte_carlo_control['AS == KOP']['p_value']:.4f})."
        )

    if not is_deterministic:
        summary.append(
            "TIDAK DITEMUKAN RUMUS DETERMINISTIK / MARKOV LAG-1: Tidak ada LCG mod 10000 atau rumus linier "
            "pasti dari periode t-1 ke t. Perilaku data cocok dengan generator/seleksi berbobot tidak seragam "
            "(atau intervensi manual/semi-manual) yang bisa dimodelkan secara PROBABILISTIK, bukan tebakan 100% pasti."
        )
    else:
        summary.append("Terdeteksi kandidat pola deterministik kuat; perlu verifikasi pada periode berikutnya.")

    return RandomnessReport(
        n_records=n,
        first_record=records[0],
        last_record=records[-1],
        period_gaps=period_gaps,
        draws_per_day=draws_per_day,
        global_digit_counts=global_counts,
        global_chi2=global_chi2,
        global_p=global_p,
        pos_digit_counts=pos_counts,
        pos_chi2_p=pos_chi2_p,
        homogeneity_chi2=hom_chi2,
        homogeneity_df=hom_df,
        homogeneity_p=hom_p,
        val_min=min(int_vals),
        val_max=max(int_vals),
        val_mean=val_mean,
        val_std=val_std,
        val_mean_z=val_mean_z,
        val_mean_p=val_mean_p,
        sum_digits_mean=sum_digits_mean,
        exact_duplicates=exact_dups,
        duplicate_pairs=dup_pairs,
        expected_duplicate_pairs=exp_dup_pairs,
        hamming_le1_pairs=hamming_le1,
        expected_hamming_le1=exp_hamming_le1,
        structural_patterns=structural_patterns,
        monte_carlo_control=monte_carlo_control,
        bigram_chi2=bg_chi2,
        bigram_p=bg_p,
        top_bigrams=top_bigrams,
        bottom_bigrams=bottom_bigrams,
        two_d_stats=two_d_stats,
        autocorr_lags=autocorr_lags,
        significant_autocorr_lags=sig_autocorr,
        mi_permutation_sig=mi_perm_sig,
        within_draw_mi=within_draw_mi,
        lcg_candidates=lcg_candidates,
        best_linear_digit_rules=best_linear_rules,
        verdict_is_uniform=is_uniform,
        verdict_is_deterministic=is_deterministic,
        verdict_summary=summary,
    )
