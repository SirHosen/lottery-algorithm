"""Fungsi matematika statistik eksak tanpa dependensi eksternal (pure Python stdlib)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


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
        # Deret daya untuk P(a, x), lalu Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(2000):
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
    for i in range(1, 2000):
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


def chi2_sf(chi2_stat: float, df: int) -> float:
    """Survival function P(Chi2_df >= chi2_stat)."""
    if df <= 0:
        return 1.0
    return regularized_gamma_q(df / 2.0, chi2_stat / 2.0)


def chi2_goodness_of_fit(observed: Sequence[int | float], expected: Sequence[float] | None = None) -> tuple[float, int, float]:
    """Hitung statistik Chi-Square, derajat kebebasan, dan p-value."""
    k = len(observed)
    total = float(sum(observed))
    if k <= 1 or total <= 0:
        return 0.0, max(0, k - 1), 1.0
    if expected is None:
        expected = [total / k] * k
    chi2 = sum(((o - e) ** 2) / e for o, e in zip(observed, expected) if e > 0)
    df = k - 1
    return chi2, df, chi2_sf(chi2, df)


def chi2_contingency(table: Sequence[Sequence[int]]) -> tuple[float, int, float]:
    """Uji Chi-Square independensi/homogenitas untuk tabel kontingensi R x C."""
    rows = len(table)
    cols = len(table[0]) if rows else 0
    row_sums = [sum(r) for r in table]
    col_sums = [sum(table[r][c] for r in range(rows)) for c in range(cols)]
    grand = sum(row_sums)
    if grand == 0 or rows < 2 or cols < 2:
        return 0.0, 0, 1.0
    chi2 = 0.0
    for r in range(rows):
        for c in range(cols):
            exp = row_sums[r] * col_sums[c] / grand
            if exp > 0:
                chi2 += (table[r][c] - exp) ** 2 / exp
    df = (rows - 1) * (cols - 1)
    return chi2, df, chi2_sf(chi2, df)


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


def shannon_entropy_bits(probs: Sequence[float]) -> float:
    """Entropi Shannon H(P) dalam satuan bit."""
    return -sum(p * math.log2(p) for p in probs if p > 0.0)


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

    # Cek berurutan naik/turun 4 digit
    if (d1 - d0 == 1 and d2 - d1 == 1 and d3 - d2 == 1) or (d0 - d1 == 1 and d1 - d2 == 1 and d2 - d3 == 1):
        tags.append("URUT-4D")

    return tags
