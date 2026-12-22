"""Fungsi matematika statistik eksak tanpa dependensi eksternal (pure Python stdlib).

Mencakup metode inti dari referensi *Analisis Matematis Hasil Undian Numerik Edisi 2.0*:
- Chi-Square goodness-of-fit, independensi/homogenitas, kuantil, dan non-central power (Cohen's w)
- Binomial eksak, Wilson score confidence interval (1927), dan ukuran sampel dua sisi
- Koreksi pengujian berganda: Bonferroni, Holm (1979), dan Benjamini–Hochberg / FDR (1995)
- Distribusi eksak jumlah digit (konvolusi/enumerasi 2D/3D/4D)
- Wald–Wolfowitz Runs test & Ljung–Box Q test (aman pada deret konstan/pendek)
- Entropi Shannon, Mutual Information (bit) & koreksi bias plug-in Miller–Madow
- Bayes Factor Dirichlet–Multinomial (BF01 / BF10) & Beta credible interval
- Paradoks ulang tahun (eksak), Brier score multi-kelas, dan Expected Value (EV / titik impas)
"""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from typing import Sequence

Z_90 = 1.6448536269514722
Z_95 = 1.959963984540054
Z_99 = 2.5758293035489004
Z_POWER_80 = 0.8416212335729143


def regularized_gamma_q(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a).

    Dipakai untuk menghitung p-value eksak uji Chi-Square: p = Q(df/2, chi2/2).
    """
    if x < 0.0 or a <= 0.0:
        return 1.0
    if x == 0.0:
        return 1.0

    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(3000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p = total * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p))

    # Continued fraction (metode Lentz) untuk Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 3000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return max(0.0, min(1.0, q))


def regularized_beta_i(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via continued fraction (Lentz)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - regularized_beta_i(1.0 - x, b, a)

    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(ln_bt)

    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, 500):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break

    return max(0.0, min(1.0, bt * h / a))


def beta_credible_interval(alpha: float, beta: float, level: float = 0.95) -> tuple[float, float]:
    """Interval kredibel equal-tailed Beta(alpha, beta) via bisection atas I_x(a, b)."""
    if not (math.isfinite(alpha) and math.isfinite(beta) and math.isfinite(level)):
        raise ValueError("Parameter Beta dan level harus berhingga.")
    if alpha <= 0.0 or beta <= 0.0 or not (0.0 < level < 1.0):
        raise ValueError("Diperlukan alpha > 0, beta > 0, dan 0 < level < 1.")
    tail = (1.0 - level) / 2.0

    def _inv(target: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if regularized_beta_i(mid, alpha, beta) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return _inv(tail), _inv(1.0 - tail)


def chi2_sf(chi2_stat: float, df: float) -> float:
    """Survival function Chi-Square sentral, termasuk derajat bebas pecahan."""
    if df <= 0:
        return 1.0
    return regularized_gamma_q(df / 2.0, chi2_stat / 2.0)


def chi2_quantile(upper_p: float, df: int) -> float:
    """Kuantil kritis c sehingga P(Chi2_df >= c) = upper_p."""
    if df <= 0:
        return 0.0
    if upper_p <= 0.0:
        return float("inf")
    if upper_p >= 1.0:
        return 0.0
    lo, hi = 0.0, max(20.0, float(df) * 4.0)
    while chi2_sf(hi, df) > upper_p:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if chi2_sf(mid, df) > upper_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def noncentral_chi2_sf(x: float, df: float, lam: float) -> float:
    """Survival P(Chi2_df(lam) >= x), dengan jalur eksak df=1 dan aproksimasi skala besar."""
    if df <= 0 or not math.isfinite(df) or lam < 0 or not all(math.isfinite(v) for v in (x, lam)):
        raise ValueError("df harus positif dan x/lambda harus berhingga; lambda tidak boleh negatif.")
    if x <= 0.0:
        return 1.0
    if lam == 0.0:
        return chi2_sf(x, df)
    if df == 1:
        root_x = math.sqrt(x)
        root_lam = math.sqrt(lam)
        right = 0.5 * math.erfc((root_x - root_lam) / math.sqrt(2.0))
        left = 0.5 * math.erfc((root_x + root_lam) / math.sqrt(2.0))
        return max(0.0, min(1.0, right + left))
    if lam > 20_000.0:
        # Patnaik three-moment approximation; exact iteration would require
        # millions of Poisson terms and suffer catastrophic underflow.
        nu = (df + 2.0 * lam) ** 3 / (df + 3.0 * lam) ** 2
        scale = (df + 3.0 * lam) / (df + 2.0 * lam)
        shift = (df + lam) - (df + 2.0 * lam) ** 2 / (df + 3.0 * lam)
        return chi2_sf((x - shift) / scale, nu)

    half_lam = 0.5 * lam
    k0 = int(half_lam)
    log_pk0 = -half_lam + k0 * math.log(half_lam) - math.lgamma(k0 + 1)
    total = math.exp(log_pk0) * chi2_sf(x, df + 2 * k0)
    lpk = log_pk0
    for k in range(k0 + 1, k0 + 800):
        lpk += math.log(half_lam) - math.log(k)
        pk = math.exp(lpk)
        total += pk * chi2_sf(x, df + 2 * k)
        if pk < 1e-13:
            break
    lpk = log_pk0
    for k in range(k0 - 1, -1, -1):
        lpk += math.log(k + 1) - math.log(half_lam)
        pk = math.exp(lpk)
        total += pk * chi2_sf(x, df + 2 * k)
        if pk < 1e-13:
            break
    return max(0.0, min(1.0, total))


def cohens_w(obs_probs: Sequence[float], exp_probs: Sequence[float]) -> float:
    """Ukuran efek Cohen's w = sqrt(sum((p1_i - p0_i)^2 / p0_i)) (Eq. 6.6)."""
    return math.sqrt(sum(((p1 - p0) ** 2) / p0 for p1, p0 in zip(obs_probs, exp_probs) if p0 > 0.0))


def chi2_power(w: float, n: float, df: int, alpha: float = 0.05) -> float:
    """Daya uji Chi-Square omnibus P(Chi2_df(n*w^2) >= crit) (Eq. 6.6)."""
    if not (math.isfinite(w) and math.isfinite(n) and math.isfinite(alpha)):
        raise ValueError("w, n, dan alpha harus berhingga.")
    if df <= 0 or not (0.0 < alpha < 1.0):
        raise ValueError("Diperlukan df > 0 dan 0 < alpha < 1.")
    if w <= 0.0 or n <= 0.0:
        return alpha
    crit = chi2_quantile(alpha, df)
    return noncentral_chi2_sf(crit, df, n * w * w)


def sample_size_chi2_power(w: float, df: int = 9, target_power: float = 0.80, alpha: float = 0.05) -> int | float:
    """Jumlah sampel minimum; efek nol tidak mungkin mencapai daya di atas alpha."""
    if not math.isfinite(w) or w < 0.0:
        raise ValueError("Cohen's w harus berhingga dan non-negatif.")
    if df <= 0 or not (0.0 < target_power < 1.0) or not (0.0 < alpha < 1.0):
        raise ValueError("Diperlukan df > 0, 0 < target_power < 1, dan 0 < alpha < 1.")
    if w == 0.0:
        return float("inf")
    lo, hi = 1, 100
    while chi2_power(w, hi, df, alpha) < target_power and hi < 50_000_000:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if chi2_power(w, mid, df, alpha) >= target_power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def minimum_detectable_w(n: float, df: int = 9, target_power: float = 0.80, alpha: float = 0.05) -> float:
    """Efek minimum Cohen's w yang dapat dideteksi pada ukuran sampel n dengan daya target."""
    if n <= 0.0:
        return float("inf")
    lo, hi = 0.0, 2.0
    while chi2_power(hi, n, df, alpha) < target_power and hi < 50.0:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if chi2_power(mid, n, df, alpha) < target_power:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_size_two_sided_prop(
    p0: float,
    p1: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Ukuran sampel uji proporsi tunggal dua sisi (Eq. 6.7 Edisi 2.0)."""
    if not all(math.isfinite(v) and 0.0 < v < 1.0 for v in (p0, p1, alpha, power)):
        raise ValueError("Diperlukan p0, p1, alpha, dan power dalam rentang terbuka (0, 1).")
    if p0 == p1:
        return float("inf")
    # Default untuk alpha=0.05, power=0.80 sesuai Tabel C.4; fallback umum lewat bisection normal
    z_a = Z_95 if abs(alpha - 0.05) < 1e-9 else (Z_99 if abs(alpha - 0.01) < 1e-9 else _norm_ppf(1.0 - alpha / 2.0))
    z_b = Z_POWER_80 if abs(power - 0.80) < 1e-9 else _norm_ppf(power)
    num = z_a * math.sqrt(p0 * (1.0 - p0)) + z_b * math.sqrt(p1 * (1.0 - p1))
    return (num / (p1 - p0)) ** 2


def _norm_ppf(prob: float) -> float:
    """Inverse CDF normal baku via bisection atas erfc."""
    if prob <= 0.0:
        return float("-inf")
    if prob >= 1.0:
        return float("inf")
    lo, hi = -10.0, 10.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * math.erfc(-mid / math.sqrt(2.0))
        if cdf < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chi2_goodness_of_fit(
    observed: Sequence[int | float],
    expected: Sequence[float] | None = None,
) -> tuple[float, int, float]:
    """Hitung statistik Chi-Square dengan validasi operand dan derajat bebas."""
    obs = [float(o) for o in observed]
    k = len(obs)
    total = sum(obs)
    if any(not math.isfinite(o) or o < 0 for o in obs):
        raise ValueError("Frekuensi observasi harus berhingga dan non-negatif.")
    if k <= 1 or total <= 0:
        return 0.0, max(0, k - 1), 1.0
    exp = [total / k] * k if expected is None else [float(e) for e in expected]
    if len(exp) != k:
        raise ValueError("Panjang observed dan expected harus sama.")
    if any(not math.isfinite(e) or e <= 0 for e in exp):
        raise ValueError("Semua frekuensi harapan harus berhingga dan > 0 (Eq. 6.1).")
    if not math.isclose(sum(exp), total, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError("Jumlah frekuensi harapan harus sama dengan jumlah observasi.")
    chi2 = sum((o - e) ** 2 / e for o, e in zip(obs, exp))
    df = k - 1
    return chi2, df, chi2_sf(chi2, df)


def chi2_contingency(table: Sequence[Sequence[int]]) -> tuple[float, int, float]:
    """Uji independensi; baris/kolom bermargin nol tidak menambah derajat bebas."""
    rows = len(table)
    cols = len(table[0]) if rows else 0
    if any(len(row) != cols for row in table):
        raise ValueError("Semua baris tabel kontingensi harus sama panjang.")
    row_sums = [sum(r) for r in table]
    col_sums = [sum(table[r][c] for r in range(rows)) for c in range(cols)]
    grand = sum(row_sums)
    active_rows = sum(v > 0 for v in row_sums)
    active_cols = sum(v > 0 for v in col_sums)
    if grand == 0 or active_rows < 2 or active_cols < 2:
        return 0.0, 0, 1.0
    chi2 = 0.0
    for r in range(rows):
        for c in range(cols):
            exp = row_sums[r] * col_sums[c] / grand
            if exp > 0:
                chi2 += (table[r][c] - exp) ** 2 / exp
            elif table[r][c] != 0:
                raise ValueError("Observasi pada sel bermargin/ekspektasi nol tidak valid.")
    df = (active_rows - 1) * (active_cols - 1)
    return chi2, df, chi2_sf(chi2, df)


def chi2_gof_auto(
    observed: Sequence[int | float],
    probabilities: Sequence[float],
    mc_runs: int = 10000,
    seed: int = 20261220,
) -> dict[str, object]:
    """GOF dengan aturan E>=5; bila jarang gunakan Monte Carlo multinomial (Bab 6.2/6.5)."""
    import random

    obs = [float(o) for o in observed]
    probs = [float(p) for p in probabilities]
    if len(obs) != len(probs) or not probs or any(p < 0 or not math.isfinite(p) for p in probs):
        raise ValueError("Probabilitas kategori tidak valid.")
    total = sum(obs)
    if total <= 0 or not math.isclose(sum(probs), 1.0, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError("Observasi harus positif dan probabilitas harus berjumlah satu.")
    exp = [total * p for p in probs]
    stat, df, p_asym = chi2_goodness_of_fit(obs, exp)
    if min(exp) >= 5.0:
        return {"statistic": stat, "df": df, "p_value": p_asym, "method": "asymptotic", "expected": exp, "mc_runs": 0, "mc_se": 0.0}
    if mc_runs <= 0:
        raise ValueError("mc_runs harus positif untuk sel jarang.")
    rng = random.Random(seed)
    n = int(round(total))
    if not math.isclose(total, n, abs_tol=1e-9):
        raise ValueError("Monte Carlo frekuensi memerlukan hitungan bulat.")
    exceed = 0
    for _ in range(mc_runs):
        sampled = [0] * len(probs)
        for category in rng.choices(range(len(probs)), weights=probs, k=n):
            sampled[category] += 1
        sim_stat, _, _ = chi2_goodness_of_fit(sampled, exp)
        if sim_stat >= stat - 1e-12:
            exceed += 1
    p_mc = (exceed + 1) / (mc_runs + 1)
    return {"statistic": stat, "df": df, "p_value": p_mc, "method": "monte_carlo", "expected": exp, "mc_runs": mc_runs, "mc_se": math.sqrt(p_mc * (1.0 - p_mc) / mc_runs)}


def binom_two_sided_p(k: int, n: int, p: float) -> float:
    """Binomial dua sisi konservatif: 2*min(ekor inklusif), tanpa memilih arah post-hoc."""
    if n < 0 or not 0 <= k <= n or not 0.0 <= p <= 1.0:
        raise ValueError("Diperlukan 0 <= k <= n dan 0 <= p <= 1.")
    return min(1.0, 2.0 * min(binom_cdf(k, n, p), binom_sf(k, n, p)))


def wilson_interval(k: int | float, n: int | float, z: float = Z_95) -> tuple[float, float]:
    """Interval kepercayaan Wilson score (1927) untuk proporsi k/n (Eq. 6.3)."""
    if not (math.isfinite(k) and math.isfinite(n) and math.isfinite(z)) or z < 0.0:
        raise ValueError("Parameter wilson_interval harus berhingga dan z >= 0.")
    if n < 0:
        raise ValueError("n tidak boleh negatif.")
    if n == 0:
        return 0.0, 1.0
    if k < 0 or k > n:
        raise ValueError(f"Diperlukan 0 <= k <= n, diterima k={k}, n={n}.")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _validate_p_values(p_values: Sequence[float]) -> list[float]:
    safe: list[float] = []
    for p in p_values:
        if not math.isfinite(p) or p < -1e-12 or p > 1.0 + 1e-12:
            raise ValueError(f"p-value harus berhingga dalam [0, 1], diterima: {p!r}")
        safe.append(max(0.0, min(1.0, float(p))))
    return safe


def bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Koreksi Bonferroni untuk mengendalikan FWER <= alpha (Bab 6.8)."""
    m = len(p_values)
    if m == 0:
        return []
    safe_p = _validate_p_values(p_values)
    return [min(1.0, p * m) for p in safe_p]


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Koreksi Holm–Bonferroni (1979) step-down yang selalu >= sekuat Bonferroni."""
    m = len(p_values)
    if m == 0:
        return []
    safe_p = _validate_p_values(p_values)
    order = sorted(range(m), key=lambda i: safe_p[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * safe_p[idx]))
        adj[idx] = running
    return adj


def bh_adjust(p_values: Sequence[float]) -> list[float]:
    """Prosedur Benjamini–Hochberg (1995) step-up pengendali FDR (Eq. 6.9, capped at 1.0)."""
    m = len(p_values)
    if m == 0:
        return []
    safe_p = _validate_p_values(p_values)
    order = sorted(range(m), key=lambda i: safe_p[i])
    adj = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        prev = min(prev, safe_p[idx] * m / rank)
        adj[idx] = max(0.0, min(1.0, prev))
    return adj


def binom_pmf(k: int, n: int, p: float) -> float:
    """P(X = k) untuk X ~ Binomial(n, p) menggunakan log-faktorial agar stabil secara numerik."""
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_comb + k * math.log(p) + (n - k) * math.log(1.0 - p))


def binom_sf(k: int, n: int, p: float) -> float:
    """Upper tail P(X >= k) untuk X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(k, n + 1)))


def binom_cdf(k: int, n: int, p: float) -> float:
    """Lower tail P(X <= k) untuk X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(0, k + 1)))


@lru_cache(maxsize=8)
def exact_digit_sum_probs(k: int = 4) -> tuple[float, ...]:
    """Distribusi eksak jumlah digit k posisi seragam 0..9 lewat konvolusi diskret."""
    dp = [1.0]
    for _ in range(k):
        nxt = [0.0] * (len(dp) + 9)
        for i, val in enumerate(dp):
            for d in range(10):
                nxt[i + d] += val * 0.1
        dp = nxt
    return tuple(dp)


def birthday_repeat_prob(n: int, space: int = 10000) -> float:
    """Peluang eksak minimal satu pengulangan dari n undian pada ruang N (Eq. 2.6)."""
    if n <= 1:
        return 0.0
    if n > space:
        return 1.0
    prob_no_repeat = 1.0
    for i in range(n):
        prob_no_repeat *= (1.0 - i / space)
    return max(0.0, min(1.0, 1.0 - prob_no_repeat))


def coupon_collector_expected(space: int = 10000) -> float:
    """Waktu tunggu rata-rata agar seluruh N string muncul minimal sekali: N * H_N."""
    return space * sum(1.0 / i for i in range(1, space + 1))


def runs_test_binary(bits: Sequence[int]) -> tuple[int, float, float, float, float]:
    """Uji Wald–Wolfowitz Runs untuk deret biner (Eq. 6.4).

    Mengembalikan (n_runs, expected_runs, sd_runs, z_score, p_two_sided).
    Aman pada deret pendek atau konstan (tidak memicu ZeroDivisionError).
    """
    n = len(bits)
    if n < 2:
        return n, float(n), 0.0, 0.0, 1.0
    n1 = sum(1 for b in bits if b)
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 1, 1.0, 0.0, 0.0, 1.0
    runs = 1 + sum(1 for i in range(1, n) if bool(bits[i]) != bool(bits[i - 1]))
    mu = (2.0 * n1 * n0) / n + 1.0
    var = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / (n * n * (n - 1.0))
    if var <= 0.0:
        return runs, mu, 0.0, 0.0, 1.0
    sd = math.sqrt(var)
    z = (runs - mu) / sd
    return runs, mu, sd, z, normal_two_sided_p(z)


def ljung_box_test(series: Sequence[float], max_lag: int = 20) -> tuple[float, int, float, list[float]]:
    """Uji Ljung–Box Q atas H lag sekaligus (Eq. 6.5).

    Mengembalikan (Q_stat, df_H, p_value, daftar_acf_lag_1_ke_H).
    Aman pada deret konstan atau terlalu pendek.
    """
    n = len(series)
    if n < 4:
        return 0.0, 0, 1.0, []
    h_max = min(max_lag, n - 2)
    mean = sum(series) / n
    centered = [x - mean for x in series]
    denom = sum(c * c for c in centered)
    if denom <= 0.0:
        return 0.0, h_max, 1.0, [0.0] * h_max
    acf = [sum(centered[t] * centered[t + h] for t in range(n - h)) / denom for h in range(1, h_max + 1)]
    q = n * (n + 2) * sum((rh * rh) / (n - h) for h, rh in enumerate(acf, start=1))
    return q, h_max, chi2_sf(q, h_max), acf


def shannon_entropy_bits(probs: Sequence[float]) -> float:
    """Entropi Shannon H(P) dalam satuan bit."""
    return -sum(p * math.log2(p) for p in probs if p > 0.0)


def brier_score_multiclass(probs: Sequence[float], target_idx: int) -> float:
    """Brier score multi-kelas sum((q_c - y_c)^2); baseline seragam K=10 adalah 0.90."""
    if not probs or not (0 <= target_idx < len(probs)):
        raise ValueError(f"target_idx tidak valid: {target_idx} untuk panjang {len(probs)}.")
    if any(not math.isfinite(p) or p < 0.0 for p in probs) or not math.isclose(sum(probs), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Probabilitas harus berhingga, non-negatif, dan berjumlah 1.")
    return sum((p - (1.0 if i == target_idx else 0.0)) ** 2 for i, p in enumerate(probs))


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Korelasi Pearson r antara dua deret sama panjang."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(dx * dy)
    return num / denom if denom > 0 else 0.0


def mutual_information(xs: Sequence[int], ys: Sequence[int]) -> float:
    """Mutual information I(X; Y) dalam nat."""
    n = len(xs)
    if n == 0 or n != len(ys):
        return 0.0
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), cnt in cxy.items():
        pxy = cnt / n
        px = cx[x] / n
        py = cy[y] / n
        mi += pxy * math.log(pxy / (px * py))
    return mi


def mutual_info_bits(xs: Sequence[int], ys: Sequence[int]) -> float:
    """Mutual information I(X; Y) dalam satuan bit (Eq. 8.2)."""
    return mutual_information(xs, ys) / math.log(2.0)


def mi_plugin_bias_bits(r: int, c: int, n: int) -> float:
    """Bias plug-in asimtotik MI (Miller–Madow) dalam bit: (r-1)(c-1) / (2 n ln 2) (Bab 8.2)."""
    if n <= 0 or r <= 1 or c <= 1:
        return 0.0
    return ((r - 1) * (c - 1)) / (2.0 * n * math.log(2.0))


def dirichlet_bayes_factor_01(counts: Sequence[int], alpha0: float = 1.0) -> tuple[float, float, float]:
    """Faktor Bayes BF01 = P(data | uniform) / P(data | Dir(alpha0,...,alpha0)).

    Mengembalikan (log10_bf10, bf01_clamped, bf10_clamped).
    Gunakan log10_bf10 untuk menghindari overflow pada efek sangat ekstrem.
    """
    k = len(counts)
    n = sum(counts)
    if k <= 1 or n == 0 or alpha0 <= 0.0:
        return 0.0, 1.0, 1.0
    log_p0 = n * math.log(1.0 / k)
    log_p1 = (
        math.lgamma(k * alpha0)
        - math.lgamma(k * alpha0 + n)
        + sum(math.lgamma(alpha0 + c) - math.lgamma(alpha0) for c in counts)
    )
    log_bf10 = log_p1 - log_p0
    log10_bf10 = log_bf10 / math.log(10.0)
    # Clamp agar aman dari OverflowError float
    bf10 = math.exp(max(-700.0, min(700.0, log_bf10)))
    bf01 = math.exp(max(-700.0, min(700.0, -log_bf10)))
    return log10_bf10, bf01, bf10


def expected_value_metrics(prob: float, net_payout_b: float, baseline_prob: float) -> dict[str, float]:
    """Hitung metrik Nilai Harapan (EV) dan titik impas (Eq. 10.1)."""
    ev = prob * net_payout_b - (1.0 - prob)
    breakeven = 1.0 / (1.0 + net_payout_b) if net_payout_b > -1.0 else 1.0
    house_margin = 1.0 - baseline_prob * (1.0 + net_payout_b)
    edge_required_x = breakeven / baseline_prob if baseline_prob > 0.0 else float("inf")
    return {
        "prob": prob,
        "net_payout_b": net_payout_b,
        "baseline_prob": baseline_prob,
        "ev_per_stake": ev,
        "breakeven_p": breakeven,
        "house_margin": house_margin,
        "edge_required_x": edge_required_x,
    }


def normal_two_sided_p(z: float) -> float:
    """Two-sided p-value dari z-score menggunakan erfc."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def classify_pattern(digits: Sequence[int]) -> list[str]:
    """Klasifikasi tag pola struktural dari 4 digit."""
    d0, d1, d2, d3 = digits[0], digits[1], digits[2], digits[3]
    tags: list[str] = []
    uniq = len({d0, d1, d2, d3})
    counts = sorted(Counter(digits).values())

    if uniq == 1:
        tags.append("AAAA (4-kembar)")
    elif d0 == d2 and d1 == d3:
        tags.append("ABAB (2D-kembar)")
    elif d0 == d1 and d2 == d3:
        tags.append("AABB")
    elif d0 == d3 and d1 == d2:
        tags.append("ABBA (palindrom)")
    elif counts == [1, 3]:
        tags.append("3-SAMA")
    elif uniq == 4:
        tags.append("ABCD (4-beda)")
    else:
        tags.append("1-PAIR")

    if d0 == d1:
        tags.append("AS==KOP")
    if d1 == d2:
        tags.append("KOP==KEPALA")
    if d2 == d3:
        tags.append("KEPALA==EKOR")

    if (d1 - d0 == 1 and d2 - d1 == 1 and d3 - d2 == 1) or (d0 - d1 == 1 and d1 - d2 == 1 and d2 - d3 == 1):
        tags.append("URUT-4D")

    return tags
