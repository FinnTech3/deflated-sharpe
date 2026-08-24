"""The statistics behind the two tests: normal tails, and the moments of a
return series.

Both tests reduce to asking how far into the tail of a distribution an observed
Sharpe ratio sits, so the two functions everything rests on are the normal
cumulative distribution and its inverse. They are written out to high accuracy
rather than pulled from a library, for the same reason as everywhere else in this
portfolio: a reader can check them, and the whole package stays dependency free.

Accuracy matters here specifically. The deflated Sharpe ratio evaluates the
inverse normal at probabilities like one minus one over several thousand, far out
in the tail, and a crude approximation there is wrong by enough to change the
verdict on a strategy.
"""

from __future__ import annotations

import math

# Euler-Mascheroni constant, needed for the expected maximum of many draws.
EULER_MASCHERONI = 0.5772156649015329


def norm_cdf(x: float) -> float:
    """The standard normal CDF by Hart's rational approximation, good to about
    1e-15 across the whole range. A short polynomial would be accurate to 1e-7,
    which is not enough once the deflation term reaches into the far tail."""
    a = abs(x)
    if a > 37.0:
        return 0.0 if x < 0 else 1.0
    e = math.exp(-a * a / 2.0)
    if a < 7.071_067_811_865_47:
        num = 3.526_249_659_989_11e-2 * a + 0.700_383_064_443_688
        num = num * a + 6.373_962_203_531_65
        num = num * a + 33.912_866_078_383
        num = num * a + 112.079_291_497_871
        num = num * a + 221.213_596_169_931
        num = num * a + 220.206_867_912_376
        den = 8.838_834_764_831_84e-2 * a + 1.755_667_163_182_64
        den = den * a + 16.064_177_579_207
        den = den * a + 86.780_732_202_946_1
        den = den * a + 296.564_248_779_674
        den = den * a + 637.333_633_378_831
        den = den * a + 793.826_512_519_948
        den = den * a + 440.413_735_824_752
        tail = e * num / den
    else:
        b = a + 0.65
        b = a + 4.0 / b
        b = a + 3.0 / b
        b = a + 2.0 / b
        b = a + 1.0 / b
        tail = e / (b * 2.506_628_274_631)
    return 1.0 - tail if x > 0 else tail


def norm_ppf(p: float) -> float:
    """The inverse normal CDF by Acklam's algorithm with one Halley refinement.

    Acklam's rational approximation is accurate to about 1e-9, and a single
    Halley step against the CDF above tightens it to full double precision, which
    the deflation term needs.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"probability must be in (0, 1), got {p}")

    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]

    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)

    # One Halley refinement against the accurate CDF.
    e = norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    x = x - u / (1 + x * u / 2)
    return x


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def stdev(values: list[float], ddof: int = 1) -> float:
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - ddof))


def skewness(values: list[float]) -> float:
    """Population skewness (the third standardised moment), the convention the
    Sharpe-ratio papers use."""
    n = len(values)
    m = mean(values)
    s = math.sqrt(sum((v - m) ** 2 for v in values) / n)
    if s == 0:
        return 0.0
    return sum((v - m) ** 3 for v in values) / n / s ** 3


def kurtosis(values: list[float]) -> float:
    """Population kurtosis (the fourth standardised moment, not excess). A normal
    distribution gives three, which is the value the Sharpe formulas expect."""
    n = len(values)
    m = mean(values)
    s2 = sum((v - m) ** 2 for v in values) / n
    if s2 == 0:
        return 3.0
    return sum((v - m) ** 4 for v in values) / n / s2 ** 2


def sharpe(returns: list[float]) -> float:
    """The per-observation Sharpe ratio: mean over standard deviation, not
    annualised. Annualising is a separate scaling and is kept out of the tests so
    the frequency never has to be guessed."""
    s = stdev(returns, ddof=1)
    if s == 0:
        return 0.0
    return mean(returns) / s
