import bisect
import csv
import os
from datetime import date, timedelta
from math import exp, log, sqrt, pi
from typing import NamedTuple


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via Horner's method (Abramowitz & Stegun 26.2.17)."""
    if x < 0:
        return 1.0 - _norm_cdf(-x)
    k = 1.0 / (1.0 + 0.2316419 * x)
    poly = k * (0.319381530
          + k * (-0.356563782
          + k * (1.781477937
          + k * (-1.821255978
          + k *  1.330274429))))
    return 1.0 - (1.0 / sqrt(2 * pi)) * exp(-0.5 * x * x) * poly


class BSPrice(NamedTuple):
    call: float
    put:  float


def black_scholes(F: float, K: float, r: float, sigma: float, T: float, t: float = 0.0) -> BSPrice:
    """
    European option price under Black-Scholes using the forward F.

    Parameters
    ----------
    F     : forward price of the underlying
    K     : strike price
    r     : continuously-compounded risk-free rate
    sigma : annualised volatility
    T     : option expiry time, in years
    t     : valuation time, in years (default 0)

    Returns
    -------
    BSPrice(call, put)  — both undiscounted then discounted by exp(-r*tau),
    where tau = T - t is the time to expiry
    """
    tau = T - t
    if tau <= 0:
        return BSPrice(call=max(F - K, 0.0), put=max(K - F, 0.0))
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    d1 = (log(F / K) + 0.5 * sigma ** 2 * tau) / (sigma * sqrt(tau))
    d2 = d1 - sigma * sqrt(tau)

    df = exp(-r * tau)
    call = df * (F * _norm_cdf(d1) - K * _norm_cdf(d2))
    put  = df * (K * _norm_cdf(-d2) - F * _norm_cdf(-d1))

    call = max(call, 0.0)
    put  = max(put, 0.0)

    return BSPrice(call=call, put=put)


def test_black_scholes() -> None:
    """Regression tests against known analytical values."""
    TOL = 1e-4

    # --- ATM call/put parity: call - put == DF * (F - K) ---
    price = black_scholes(F=100, K=100, r=0.05, sigma=0.20, T=1.0)
    parity = exp(-0.05 * 1.0) * (100 - 100)
    assert abs((price.call - price.put) - parity) < TOL, "put-call parity failed"

    # --- Known reference value: F=110, K=100, r=0.05, sigma=0.25, T=0.5 ---
    # d1=(ln(1.1)+0.5*0.0625*0.5)/(0.25*√0.5)≈0.6277, d2≈0.4509 → call≈13.109
    price = black_scholes(F=110, K=100, r=0.05, sigma=0.25, T=0.5)
    assert abs(price.call - 13.109) < 0.01, f"call price off: {price.call:.4f}"

    # --- Deep ITM call approaches DF*(F-K) ---
    price = black_scholes(F=200, K=100, r=0.05, sigma=0.20, T=1.0)
    lower_bound = exp(-0.05) * (200 - 100)
    assert price.call > lower_bound * 0.99, "deep ITM call below intrinsic"

    # --- Zero expiry returns intrinsic ---
    price = black_scholes(F=105, K=100, r=0.05, sigma=0.20, T=0.0)
    assert price.call == 5.0 and price.put == 0.0, "zero-expiry intrinsic failed"

    print("All Black-Scholes tests passed.")


def exponential_decay(t: float, lam: float) -> float:
    """
    Return lam * exp(-lam * t).

    Represents the PDF of an exponential distribution with rate lam,
    also used as a hazard / intensity function in credit and survival models.

    Parameters
    ----------
    t   : time (>= 0)
    lam : rate parameter (> 0)
    """
    if lam <= 0:
        raise ValueError("lam must be positive")
    if t < 0:
        raise ValueError("t must be >= 0")
    return lam * exp(-lam * t)


class DiscountFactor:
    """
    Stores a zero rate curve (dates + continuously-compounded zero rates)
    and computes discount factors via linear interpolation.
    """

    def __init__(self, dates: list[date], zero_rates: list[float]):
        if len(dates) != len(zero_rates):
            raise ValueError("dates and zero_rates must have the same length")
        if len(dates) < 1:
            raise ValueError("at least one date/rate pair is required")

        # Sort by date so interpolation is well-defined
        paired = sorted(zip(dates, zero_rates), key=lambda x: x[0])
        self._dates, self._rates = zip(*paired)
        origin_date = dates[0]

    @classmethod
    def from_year_fractions(
        cls,
        year_fractions: list[float],
        spot_rates: list[float],
        origin_date: date | None = None,
    ) -> "DiscountFactor":
        """
        Alternate constructor: build a curve from ACT/365 year fractions
        (float years from origin_date) and spot rates, instead of explicit
        calendar dates.

        Parameters
        ----------
        year_fractions : tenors in years from origin_date (e.g. [0.5, 1, 2, 5, 10])
        spot_rates     : continuously-compounded zero rate at each tenor
        origin_date    : calendar date corresponding to year_fractions[i] == 0;
                          defaults to today
        """
        if origin_date is None:
            origin_date = date.today()
        dates = [origin_date + timedelta(days=round(t * 365.0)) for t in year_fractions]
        return cls(dates, spot_rates)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def origin_date(self) -> date:
        """Return the curve's earliest (reference) date."""
        return self._dates[0]

    def zero_rate(self, target_date: date) -> float:
        """Return the interpolated zero rate for target_date."""
        return self._interpolate_rate(target_date)

    def zero_rate_from_years(self, t: float) -> float:
        """
        Return the interpolated zero rate for t years from the first curve date.

        Uses the same ACT/365 convention as the rest of the curve.
        Flat extrapolation beyond curve ends.
        """
        if t < 0:
            raise ValueError("t must be >= 0")
        year_fracs = self._year_fractions()
        rates = self._rates

        if t <= year_fracs[0]:
            return rates[0]
        if t >= year_fracs[-1]:
            return rates[-1]

        i = bisect.bisect_right(year_fracs, t) - 1
        alpha = (t - year_fracs[i]) / (year_fracs[i + 1] - year_fracs[i])
        return rates[i] + alpha * (rates[i + 1] - rates[i])

    def discount_factor_difference(self, t: float, tau: float) -> float:
        """
        Return DF(t) - DF(t + tau), where each discount factor is computed
        from the interpolated zero rate at that maturity:

            DF(t) = exp(-r(t) * t)

        Parameters
        ----------
        t   : start time in years (>= 0)
        tau : tenor in years (> 0)
        """
        if t < 0:
            raise ValueError("t must be >= 0")
        if tau <= 0:
            raise ValueError("tau must be positive")
        #df_t       = exp(-self.zero_rate_from_years(t)       * t)
        #df_t_tau   = exp(-self.zero_rate_from_years(t + tau) * (t + tau))

        zero_rate_t = self.zero_rate_from_years(t)
        df_t       = exp(-self.zero_rate_from_years(t)       * t)
        df_tau = exp(-self.zero_rate_from_years(t)* tau)
        df_diff = df_t * (1 - df_tau)
        if df_diff < 0:
            print(f"Warning: discount factor difference negative: t={t}, tau={tau}, df_t={df_t:.6f}, df_tau={df_tau:.6f}, df_diff={df_diff:.6f}, zero_rate_t={zero_rate_t:.6f}")   

        assert df_diff >= 0, "discount factor difference should be non-negative"
        return df_diff

    def hazard_rate(self, t: float, lam: float) -> float:
        """
        Return lam * exp(-lam * t).

        Convenience wrapper around the module-level exponential_decay so the
        function is accessible from a DiscountFactor instance.
        """
        return exponential_decay(t, lam)

    def discount_factor(self, valuation_date: date, target_date: date) -> float:
        """
        Return the discount factor from valuation_date to target_date.

        DF = exp(-r * T)

        where r is the interpolated continuously-compounded zero rate
        and T is the time in years (ACT/365).
        """

        if ( valuation_date < self.origin_date() ) or ( target_date < self.origin_date() ):
            raise ValueError("valuation_date and target_date must be >= origin_date")
        
        if target_date < valuation_date:
            raise ValueError("target_date must be >= valuation_date")
        if target_date == valuation_date:
            return 1.0

        T = (target_date - self.origin_date()).days / 365.0
        r = self._interpolate_rate(target_date)        

        T2 = (valuation_date - self.origin_date()).days / 365.0 
        r2 = self._interpolate_rate(valuation_date)

        df = exp(-r * T) / exp(-r2 * T2)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _year_fractions(self) -> list[float]:
        """ACT/365 year fractions of each curve pillar from the first date."""
        origin = self._dates[0].toordinal()
        return [(d.toordinal() - origin) / 365.0 for d in self._dates]

    def _interpolate_rate(self, target_date: date) -> float:
        """Linear interpolation / flat extrapolation of zero rates."""
        dates, rates = self._dates, self._rates

        if target_date <= dates[0]:
            return rates[0]
        if target_date >= dates[-1]:
            return rates[-1]

        # Find the surrounding pillars
        for i in range(len(dates) - 1):
            if dates[i] <= target_date <= dates[i + 1]:
                t0 = dates[i].toordinal()
                t1 = dates[i + 1].toordinal()
                t  = target_date.toordinal()
                alpha = (t - t0) / (t1 - t0)
                return rates[i] + alpha * (rates[i + 1] - rates[i])

        return rates[-1]  # unreachable, but satisfies type checker


def read_curves_from_file(filename: str, curve_start_date: date) -> list["DiscountFactor"]:
    """
    Read a list of zero rate curves from a CSV file, one curve per path
    column. The file format matches HullWhite1F.save_simulated_paths:
    header "t,zero_rate,path_0,path_1,...,path_{n-1}", where each row is
    a year fraction from curve_start_date and one value per path.

    Each path column is treated as a zero rate curve in its own right:
    curve i's rate at year fraction t is that row's path_i value, floored
    at 0 (simulated rates can go negative; a floor keeps the curve usable).
    """
    with open(filename, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_paths = len(header) - 2
        year_fractions: list[float] = []
        path_cols: list[list[float]] = [[] for _ in range(n_paths)]
        for row in reader:
            year_fractions.append(float(row[0]))
            for i in range(n_paths):
                path_cols[i].append(max(float(row[2 + i]), 0.0))

    return [
        DiscountFactor.from_year_fractions(year_fractions, path_cols[i], curve_start_date)
        for i in range(n_paths)
    ]


class ForwardCurve:
    """
    Stores a simple/instantaneous forward rate curve (year fractions from
    curve_start_date + forward rates), linearly interpolated between
    pillars and flat-extrapolated beyond either end.
    """

    def __init__(
        self,
        year_fractions: list[float],
        forward_rates: list[float],
        curve_start_date: date,
    ):
        if len(year_fractions) != len(forward_rates):
            raise ValueError("year_fractions and forward_rates must have the same length")
        if len(year_fractions) < 1:
            raise ValueError("at least one year fraction/rate pair is required")

        paired = sorted(zip(year_fractions, forward_rates), key=lambda x: x[0])
        self._year_fractions, self._forward_rates = zip(*paired)
        self.curve_start_date = curve_start_date

        # Cumulative integral of f(s) ds up to each pillar (flat
        # extrapolation of f(0) = forward_rates[0] before the first pillar).
        cum = []
        prev_t, prev_f, running = 0.0, self._forward_rates[0], 0.0
        for yf, rate in zip(self._year_fractions, self._forward_rates):
            running += 0.5 * (prev_f + rate) * (yf - prev_t)
            cum.append(running)
            prev_t, prev_f = yf, rate
        self._cum_integral = cum

    @classmethod
    def from_zero_rates(
        cls,
        year_fractions: list[float],
        zero_rates: list[float],
        curve_start_date: date,
    ) -> "ForwardCurve":
        """
        Alternate constructor: back out the piecewise-linear forward rates
        that exactly reproduce the given spot zero rates at each pillar,
        i.e. solve R(t_i) * t_i = integral_0^{t_i} f(s) ds for f, using the
        same trapezoidal segment model as __init__.

        Parameters
        ----------
        year_fractions : tenors in years from curve_start_date
        zero_rates     : continuously-compounded spot zero rate at each tenor
        curve_start_date : calendar date corresponding to year_fractions[i] == 0
        """
        if len(year_fractions) != len(zero_rates):
            raise ValueError("year_fractions and zero_rates must have the same length")
        if len(year_fractions) < 1:
            raise ValueError("at least one year fraction/rate pair is required")

        paired = sorted(zip(year_fractions, zero_rates), key=lambda x: x[0])
        yfs, zrs = zip(*paired)

        forward_rates = []
        prev_t, prev_f, prev_integral = 0.0, None, 0.0
        for t, R in zip(yfs, zrs):
            integral = R * t
            if t == 0.0:
                f = R  # as t -> 0, the zero rate converges to the instantaneous forward rate
            elif prev_f is None:
                # first pillar has t > 0: assume a flat segment from 0 to t,
                # matching __init__'s flat extrapolation before the first pillar
                f = R
            else:
                f = 2.0 * (integral - prev_integral) / (t - prev_t) - prev_f
            forward_rates.append(f)
            prev_t, prev_f, prev_integral = t, f, integral

        return cls(list(yfs), forward_rates, curve_start_date)

    def forward_rate(self, t: float) -> float:
        """Linearly interpolated (flat-extrapolated) forward rate at year fraction t."""
        if t < 0:
            raise ValueError("t must be >= 0")
        yfs, rates = self._year_fractions, self._forward_rates

        if t <= yfs[0]:
            return rates[0]
        if t >= yfs[-1]:
            return rates[-1]

        i = bisect.bisect_right(yfs, t) - 1
        alpha = (t - yfs[i]) / (yfs[i + 1] - yfs[i])
        return rates[i] + alpha * (rates[i + 1] - rates[i])

    def calcDF(self, t: float) -> float:
        """
        Discount factor DF(t) = exp(-integral_0^t f(s) ds), where f is this
        curve's piecewise-linear forward rate, integrated exactly via the
        trapezoidal rule over each linear segment.
        """
        if t < 0:
            raise ValueError("t must be >= 0")
        if t == 0:
            return 1.0

        yfs, rates = self._year_fractions, self._forward_rates
        if t <= yfs[0]:
            integral = rates[0] * t
        elif t >= yfs[-1]:
            integral = self._cum_integral[-1] + rates[-1] * (t - yfs[-1])
        else:
            i = bisect.bisect_right(yfs, t) - 1
            base = self._cum_integral[i]
            f_t = self.forward_rate(t)
            integral = base + 0.5 * (rates[i] + f_t) * (t - yfs[i])

        return exp(-integral)

    def spot_zero_rates(self, dates: list[float]) -> list[float]:
        """
        Return the spot (continuously-compounded) zero rate at each given
        year fraction, derived from this forward curve via
        R(t) = -ln(DF(t)) / t.

        R(0) is defined as the curve's forward rate at t=0.
        """
        rates = []
        for t in dates:
            if t < 0:
                raise ValueError("all dates must be >= 0")
            rates.append(self._forward_rates[0] if t == 0 else -log(self.calcDF(t)) / t)
        return rates


def test_forward_curve() -> None:
    """Regression tests for ForwardCurve against flat and sloped forward curves."""
    TOL = 1e-9
    start = date(2026, 1, 1)

    # --- Flat forward curve: DF(t) == exp(-r*t) exactly ---
    flat_rate = 0.04
    flat = ForwardCurve([0.0, 10.0], [flat_rate, flat_rate], start)
    for t in [0.0, 0.25, 1.0, 3.7, 10.0, 20.0]:
        assert abs(flat.calcDF(t) - exp(-flat_rate * t)) < TOL, f"flat DF mismatch at t={t}"
        assert abs(flat.forward_rate(t) - flat_rate) < TOL, f"flat forward rate mismatch at t={t}"

    # --- calcDF(0) == 1.0 regardless of curve shape ---
    sloped = ForwardCurve([0.0, 1.0, 2.0, 5.0], [0.03, 0.035, 0.04, 0.05], start)
    assert sloped.calcDF(0.0) == 1.0, "DF(0) should be exactly 1.0"

    # --- forward_rate interpolates linearly between pillars ---
    assert abs(sloped.forward_rate(0.5) - 0.0325) < TOL, "midpoint forward rate mismatch"

    # --- forward_rate flat-extrapolates beyond the last pillar ---
    assert abs(sloped.forward_rate(10.0) - 0.05) < TOL, "extrapolated forward rate mismatch"

    # --- calcDF matches brute-force numerical integration (fine trapezoidal grid) ---
    def _brute_force_df(curve: ForwardCurve, t: float, n: int = 200_000) -> float:
        h = t / n
        total = 0.5 * (curve.forward_rate(0.0) + curve.forward_rate(t))
        for i in range(1, n):
            total += curve.forward_rate(i * h)
        return exp(-total * h)

    for t in [0.5, 1.0, 2.0, 3.5, 5.0, 8.0]:
        exact = sloped.calcDF(t)
        brute = _brute_force_df(sloped, t)
        assert abs(exact - brute) < 1e-6, f"calcDF vs brute force mismatch at t={t}: {exact:.8f} vs {brute:.8f}"

    # --- DF is monotonically decreasing for a positive-rate curve ---
    dfs = [sloped.calcDF(t) for t in [0.0, 1.0, 2.0, 5.0, 8.0]]
    assert all(dfs[i] > dfs[i + 1] for i in range(len(dfs) - 1)), "DF should be strictly decreasing"

    # --- spot_zero_rates: flat curve returns the flat rate everywhere, including t=0 ---
    flat_zr = flat.spot_zero_rates([0.0, 0.25, 1.0, 3.7, 10.0])
    assert all(abs(r - flat_rate) < TOL for r in flat_zr), "flat spot zero rates mismatch"

    # --- spot_zero_rates: matches -ln(DF(t))/t for a sloped curve ---
    query_dates = [0.0, 0.5, 1.0, 2.0, 5.0, 8.0]
    sloped_zr = sloped.spot_zero_rates(query_dates)
    assert sloped_zr[0] == sloped.forward_rate(0.0), "R(0) should equal the curve's forward rate at t=0"
    for t, r in zip(query_dates[1:], sloped_zr[1:]):
        expected_r = -log(sloped.calcDF(t)) / t
        assert abs(r - expected_r) < TOL, f"spot zero rate mismatch at t={t}"

    # --- Invalid construction rejected ---
    try:
        ForwardCurve([0.0, 1.0], [0.03], start)
        assert False, "expected ValueError for mismatched lengths"
    except ValueError:
        pass
    try:
        ForwardCurve([], [], start)
        assert False, "expected ValueError for empty curve"
    except ValueError:
        pass

    # --- from_zero_rates: flat curve round-trips to the same flat forward rate ---
    flat_from_zr = ForwardCurve.from_zero_rates([0.0, 1.0, 5.0, 10.0],
                                                 [flat_rate, flat_rate, flat_rate, flat_rate], start)
    for t in [0.0, 0.5, 1.0, 3.7, 5.0, 10.0, 20.0]:
        assert abs(flat_from_zr.forward_rate(t) - flat_rate) < TOL, f"flat round-trip mismatch at t={t}"

    # --- from_zero_rates: round-trips a sloped curve's own spot zero rates ---
    sloped_pillars = [0.0, 1.0, 2.0, 5.0]
    sloped_zero_rates = sloped.spot_zero_rates(sloped_pillars)
    reconstructed = ForwardCurve.from_zero_rates(sloped_pillars, sloped_zero_rates, start)
    for i, t in enumerate(sloped_pillars):
        assert abs(reconstructed.forward_rate(t) - sloped._forward_rates[i]) < TOL, \
            f"reconstructed forward rate mismatch at pillar t={t}"
    # calcDF at the pillars (and off-pillar points) should match the original curve
    for t in [0.0, 0.5, 1.0, 1.5, 2.0, 3.5, 5.0]:
        assert abs(reconstructed.calcDF(t) - sloped.calcDF(t)) < TOL, f"reconstructed DF mismatch at t={t}"
    # and its own implied spot zero rates should match the zero rates it was built from
    for t, R in zip(sloped_pillars, sloped_zero_rates):
        assert abs(reconstructed.spot_zero_rates([t])[0] - R) < TOL, \
            f"reconstructed zero rate mismatch at t={t}"

    # --- from_zero_rates: first pillar at t > 0 (no explicit t=0 point) ---
    no_zero_pillar = ForwardCurve.from_zero_rates([1.0, 2.0, 5.0], [0.03, 0.035, 0.04], start)
    assert abs(no_zero_pillar.forward_rate(1.0) - 0.03) < TOL, \
        "first-pillar forward rate should equal its own zero rate"
    for t, R in zip([1.0, 2.0, 5.0], [0.03, 0.035, 0.04]):
        assert abs(no_zero_pillar.spot_zero_rates([t])[0] - R) < TOL, \
            f"no-zero-pillar round-trip mismatch at t={t}"

    print("All ForwardCurve tests passed.")


class FixedLeg:
    """
    Fixed leg of a swap: a stream of fixed-rate cashflows paid periodically
    from start_date out to maturity (T years from start_date).
    """

    def __init__(
        self,
        start_date: date,
        fixed_rate: float,
        T: float,
        payment_frequency: int,
        notional: float = 1.0,
    ):
        if T <= 0:
            raise ValueError("T must be positive")
        if payment_frequency <= 0:
            raise ValueError("payment_frequency must be positive")

        self.start_date = start_date
        self.fixed_rate = fixed_rate
        self.T = T
        self.payment_frequency = payment_frequency
        self.notional = notional

    def payment_dates(self) -> list[date]:
        """ACT/365 payment dates, spaced 1/payment_frequency years apart."""
        n_payments = round(self.T * self.payment_frequency)
        return [
            self.start_date + timedelta(days=round(365.0 * k / self.payment_frequency))
            for k in range(1, n_payments + 1)
        ]

    def npv(self, valuation_date: date, discount_curve: DiscountFactor) -> float:
        """
        Discount each fixed-rate cashflow back to valuation_date and sum.

        Cashflows on or before valuation_date have already been paid and
        are excluded.
        """
        cashflow = self.notional * self.fixed_rate / self.payment_frequency
        return sum(
            cashflow * discount_curve.discount_factor(valuation_date, pay_date)
            for pay_date in self.payment_dates()
            if pay_date > valuation_date
        )


def test_fixed_leg() -> None:
    """Regression tests for FixedLeg.npv against a hand-computed flat curve."""
    TOL = 1e-8
    start = date(2026, 1, 1)
    r = 0.05

    # Flat curve: a single pillar gives the same zero rate everywhere
    flat_curve = DiscountFactor([start], [r])

    # --- 2y leg, semi-annual, notional 100: NPV at start == sum of DF'd cashflows ---
    leg = FixedLeg(start_date=start, fixed_rate=0.04, T=2.0, payment_frequency=2, notional=100.0)
    cashflow = 100.0 * 0.04 / 2
    dates = leg.payment_dates()
    expected = sum(cashflow * exp(-r * (d - start).days / 365.0) for d in dates)
    npv = leg.npv(start, flat_curve)
    assert abs(npv - expected) < TOL, f"NPV mismatch: {npv:.6f} vs {expected:.6f}"

    # --- Four payment dates, spaced 6 months apart ---
    assert len(dates) == 4, f"expected 4 payments, got {len(dates)}"
    assert dates[-1] == start + timedelta(days=730), "final payment date off"

    # --- Valuing after the first payment excludes it from NPV ---
    npv_after_first = leg.npv(dates[0], flat_curve)
    expected_after_first = sum(cashflow * exp(-r * (d - dates[0]).days / 365.0) for d in dates[1:])
    assert abs(npv_after_first - expected_after_first) < TOL, "post-payment NPV mismatch"

    # --- Valuing at/after the final payment gives zero NPV ---
    assert leg.npv(dates[-1], flat_curve) == 0.0, "NPV should be zero at maturity"

    print("All FixedLeg tests passed.")


class FloatLeg:
    """
    Floating leg of a swap: a stream of cashflows paid periodically from
    start_date out to maturity (T years from start_date), each sized off
    a spot rate (read from a forecast curve at the payment date) plus a
    fixed spread.
    """

    def __init__(
        self,
        start_date: date,
        spread: float,
        forecast_curve: DiscountFactor,
        T: float,
        payment_frequency: int,
        notional: float = 1.0,
    ):
        if T <= 0:
            raise ValueError("T must be positive")
        if payment_frequency <= 0:
            raise ValueError("payment_frequency must be positive")

        self.start_date = start_date
        self.spread = spread
        self.forecast_curve = forecast_curve
        self.T = T
        self.payment_frequency = payment_frequency
        self.notional = notional

    def payment_dates(self) -> list[date]:
        """ACT/365 payment dates, spaced 1/payment_frequency years apart."""
        n_payments = round(self.T * self.payment_frequency)
        return [
            self.start_date + timedelta(days=round(365.0 * k / self.payment_frequency))
            for k in range(1, n_payments + 1)
        ]

    def spot_rate(self, payment_date: date) -> float:
        """Interpolated zero rate off the forecast curve at payment_date."""
        return self.forecast_curve.zero_rate(payment_date)

    def float_rate(self, payment_date: date) -> float:
        """Floating rate for the period ending on payment_date: spot rate + spread."""
        return self.spot_rate(payment_date) + self.spread

    def npv(self, valuation_date: date, discount_curve: DiscountFactor) -> float:
        """
        Discount each floating-rate cashflow back to valuation_date and sum.

        Cashflows on or before valuation_date have already been paid and
        are excluded.
        """
        return sum(
            self.notional * self.float_rate(pay_date) / self.payment_frequency
            * discount_curve.discount_factor(valuation_date, pay_date)
            for pay_date in self.payment_dates()
            if pay_date > valuation_date
        )


def test_float_leg() -> None:
    """Regression tests for FloatLeg.npv against a hand-computed flat curve."""
    TOL = 1e-8
    start = date(2026, 1, 1)
    forecast_rate = 0.03
    discount_rate = 0.05
    spread = 0.01

    # Flat curves: a single pillar gives the same zero rate everywhere
    forecast_curve = DiscountFactor([start], [forecast_rate])
    discount_curve = DiscountFactor([start], [discount_rate])

    # --- 2y leg, semi-annual, notional 100: NPV at start == sum of DF'd cashflows ---
    leg = FloatLeg(start_date=start, spread=spread, forecast_curve=forecast_curve,
                   T=2.0, payment_frequency=2, notional=100.0)
    dates = leg.payment_dates()
    float_rate = forecast_rate + spread  # flat forecast curve -> same rate every period
    cashflow = 100.0 * float_rate / 2
    expected = sum(cashflow * exp(-discount_rate * (d - start).days / 365.0) for d in dates)
    npv = leg.npv(start, discount_curve)
    assert abs(npv - expected) < TOL, f"NPV mismatch: {npv:.6f} vs {expected:.6f}"

    # --- Four payment dates, spaced 6 months apart ---
    assert len(dates) == 4, f"expected 4 payments, got {len(dates)}"
    assert dates[-1] == start + timedelta(days=730), "final payment date off"

    # --- Forecast and discount curves are independent ---
    same_curve_npv = leg.npv(start, forecast_curve)
    assert abs(same_curve_npv - npv) > TOL, "NPV should differ when discounting off forecast curve"

    # --- Valuing after the first payment excludes it from NPV ---
    npv_after_first = leg.npv(dates[0], discount_curve)
    expected_after_first = sum(
        cashflow * exp(-discount_rate * (d - dates[0]).days / 365.0) for d in dates[1:]
    )
    assert abs(npv_after_first - expected_after_first) < TOL, "post-payment NPV mismatch"

    # --- Valuing at/after the final payment gives zero NPV ---
    assert leg.npv(dates[-1], discount_curve) == 0.0, "NPV should be zero at maturity"

    print("All FloatLeg tests passed.")


class Swap:
    """
    Vanilla interest-rate swap: a fixed leg and a float leg, valued from
    the perspective of either the fixed-rate payer ("PAY") or receiver
    ("REC").
    """

    def __init__(self, fixed_leg: FixedLeg, float_leg: FloatLeg, pay_or_rec: str):
        if pay_or_rec not in ("PAY", "REC"):
            raise ValueError("pay_or_rec must be 'PAY' or 'REC'")

        self.fixed_leg = fixed_leg
        self.float_leg = float_leg
        self.pay_or_rec = pay_or_rec

    def npv(self, valuation_date: date, discount_curve: DiscountFactor) -> float:
        """
        NPV from the swap holder's perspective:
          PAY (pays fixed, receives float): float leg NPV - fixed leg NPV
          REC (receives fixed, pays float): fixed leg NPV - float leg NPV
        """
        fixed_npv = self.fixed_leg.npv(valuation_date, discount_curve)
        float_npv = self.float_leg.npv(valuation_date, discount_curve)
        if self.pay_or_rec == "PAY":
            return float_npv - fixed_npv
        return fixed_npv - float_npv


def test_swap() -> None:
    """Regression tests for Swap.npv against directly-computed leg NPVs."""
    TOL = 1e-8
    start = date(2026, 1, 1)
    forecast_curve = DiscountFactor([start], [0.03])
    discount_curve = DiscountFactor([start], [0.05])

    fixed_leg = FixedLeg(start_date=start, fixed_rate=0.04, T=2.0,
                         payment_frequency=2, notional=100.0)
    float_leg = FloatLeg(start_date=start, spread=0.01, forecast_curve=forecast_curve,
                         T=2.0, payment_frequency=2, notional=100.0)

    fixed_npv = fixed_leg.npv(start, discount_curve)
    float_npv = float_leg.npv(start, discount_curve)

    # --- PAY: float - fixed ---
    pay_swap = Swap(fixed_leg, float_leg, "PAY")
    assert abs(pay_swap.npv(start, discount_curve) - (float_npv - fixed_npv)) < TOL, \
        "PAY swap NPV mismatch"

    # --- REC: fixed - float ---
    rec_swap = Swap(fixed_leg, float_leg, "REC")
    assert abs(rec_swap.npv(start, discount_curve) - (fixed_npv - float_npv)) < TOL, \
        "REC swap NPV mismatch"

    # --- PAY and REC on the same legs are mirror images ---
    assert abs(pay_swap.npv(start, discount_curve) + rec_swap.npv(start, discount_curve)) < TOL, \
        "PAY/REC NPVs should cancel out"

    # --- Invalid flag rejected ---
    try:
        Swap(fixed_leg, float_leg, "SELL")
        assert False, "expected ValueError for invalid pay_or_rec"
    except ValueError:
        pass

    print("All Swap tests passed.")


def test_read_curves_from_file() -> None:
    """Regression tests for read_curves_from_file against a Hull-White-style CSV."""
    import os
    import tempfile
    from hull_white import HullWhite1F  # lazy import: hull_white depends on discount_factor

    start = date(2026, 1, 1)
    flat_rate = 0.04
    curve = ForwardCurve([0.0], [flat_rate], start)
    model = HullWhite1F(curve, a=0.1, sigma=0.01)

    T, n_steps, n_paths = 1.0, 4, 3
    fd, filename = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        model.save_simulated_paths(filename, T, n_steps, n_paths, seed=1)

        curves = read_curves_from_file(filename, start)
        assert len(curves) == n_paths, "unexpected number of curves"

        # --- re-read the file directly to check against ---
        with open(filename, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            year_fractions = []
            path_cols = [[] for _ in range(n_paths)]
            for row in reader:
                year_fractions.append(float(row[0]))
                for i in range(n_paths):
                    path_cols[i].append(float(row[2 + i]))

        for i, c in enumerate(curves):
            assert c.origin_date() == start, "curve origin date mismatch"
            for k, t in enumerate(year_fractions):
                target_date = start + timedelta(days=round(t * 365.0))
                assert c.zero_rate(target_date) == max(path_cols[i][k], 0.0), \
                    f"curve {i} rate mismatch at t={t}"
    finally:
        os.remove(filename)

    # --- negative rates in the file are floored to 0 ---
    fd, filename = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "zero_rate", "path_0"])
            writer.writerow([0.0, flat_rate, -0.02])
            writer.writerow([1.0, flat_rate, -0.01])
            writer.writerow([2.0, flat_rate, 0.03])

        curves = read_curves_from_file(filename, start)
        assert len(curves) == 1, "unexpected number of curves"
        c = curves[0]
        assert c.zero_rate(start) == 0.0, "negative rate at t=0 should be floored to 0"
        assert c.zero_rate(start + timedelta(days=365)) == 0.0, \
            "negative rate at t=1 should be floored to 0"
        assert c.zero_rate(start + timedelta(days=730)) == 0.03, \
            "positive rate should be left unchanged"
    finally:
        os.remove(filename)

    print("All read_curves_from_file tests passed.")


def test_swap_integrand(
    start_date: date,
    fixed_rate: float,
    spread: float,
    T: float,
    curves: list["DiscountFactor"],
    pay_frequency: int = 2,
    pay_or_rec: str = "PAY",
) -> tuple[float, list[float]]:
    """
    Build a fixed leg, a float leg, and a pay/receive swap from the given
    terms, then value the swap-NPV composite integrand once per curve in
    curves (each curve serving as both the float leg's forecast curve and
    the discounting curve for that scenario), averaging across all of them
    the same way the option integrand is averaged above.

    Parameters
    ----------
    start_date    : swap start date
    fixed_rate    : fixed leg rate
    spread        : float leg spread over each curve's forecast rate
    T             : swap tenor in years
    curves        : DiscountFactor curves, one per simulated scenario
    pay_frequency : payments per year for both legs (default 2)
    pay_or_rec    : "PAY" or "REC"

    Returns
    -------
    (average_value, per_curve_values)
    """
    from numerical_integration import NumericalIntegrator

    tau, lam = 1.0/12.0, 0.02
    fixed_leg = FixedLeg(start_date=start_date, fixed_rate=fixed_rate, T=T,
                         payment_frequency=pay_frequency, notional=1.0)

    ig = NumericalIntegrator(lambda _: 0.0)
    vals = []
    for c in curves:
        float_leg = FloatLeg(start_date=start_date, spread=spread, forecast_curve=c,
                             T=T, payment_frequency=pay_frequency, notional=1.0)
        swap = Swap(fixed_leg, float_leg, pay_or_rec)
        ig.set_swap_npv_integrand(swap, c, tau, lam)
        vals.append(ig.simpson(T, 100))

    avg_val = sum(vals) / len(vals)

    print(f"Swap integrand ({pay_or_rec}, fixed={fixed_rate:.2%}, spread={spread:.2%}, T={T}yr):")
    # for i, v in enumerate(vals):
    #     print(f"  path {i}: {v:.6f}")
    print(f"  average over {len(vals)} curves: {avg_val:.6f}")

    assert len(vals) == len(curves), "expected one integrated value per curve"
    assert all(v >= 0.0 for v in vals), "swap NPV integrand should be non-negative"
    assert abs(avg_val - sum(vals) / len(curves)) < 1e-12, "average mismatch"

    return avg_val, vals


# ----------------------------------------------------------------------
# Quick demo
# ----------------------------------------------------------------------
if __name__ == "__main__":


    #test_forward_curve()

    #test_read_curves_from_file()

    print("The starting of all test results")

    valuation = date(2026, 1, 1)

    #dates_fl1 = [0, 1.0, 2.0, 5.0, 10.0]
    #zero_rates = [0.045, 0.047, 0.049, 0.052, 0.055]  # e.g. 4.5 % … 5.5 %
    #df_curve = DiscountFactor.from_year_fractions(dates_fl1, zero_rates, valuation)


    dates_fl1 = [0, 0.25, 1, 2, 3, 5, 10, 30]
    zero_rates1 = [0.035, 0.038, 0.04, 0.042, 0.040, 0.045, 0.05, 0.048]  # e.g. 3.5 % … 5 %
    df_curve  = DiscountFactor.from_year_fractions(dates_fl1, zero_rates1, valuation)

    dates_fl2 = [0, 0.25, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0]
    zero_rates2 = [0.035, 0.038, 0.04, 0.042, 0.040, 0.045, 0.05, 0.048]  # e.g. 3.5 % … 5 %
    index_curve = DiscountFactor.from_year_fractions(dates_fl2, zero_rates2, valuation)

    filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), "discount_curve_paths.csv")
    curves = read_curves_from_file(filename, valuation)
    print(f"Number of curves read: {len(curves)}")

    targets = [
        date(2026, 10, 4),   # ~3 months
        date(2027, 7, 4),    # 1 year
        date(2028, 1, 4),    # 1.5 years
        date(2031, 7, 4),    # 5 years
        date(2036, 7, 4),    # 10 years
    ]

    print(f"{'Target date':<15} {'T (yrs)':>8} {'Zero rate':>10} {'DF':>10}")
    print("-" * 47)
    for t in targets:
        T  = (t - valuation).days / 365.0
        r  = df_curve.zero_rate(t)
        df = df_curve.discount_factor(valuation, t)
        print(f"{str(t):<15} {T:>8.4f} {r:>10.4%} {df:>10.6f}")

    print()
    test_black_scholes()

    print()
    print(f"{'F':>6} {'K':>6} {'sigma':>6} {'T':>5}   {'call':>10} {'put':>10}")
    print("-" * 48)
    cases = [(100, 100, 0.20, 1.0), (110, 100, 0.25, 0.5), (90, 100, 0.30, 2.0)]
    for F, K, sigma, T in cases:
        p = black_scholes(F=F, K=K, r=0.05, sigma=sigma, T=T)
        print(f"{F:>6} {K:>6} {sigma:>6.2f} {T:>5.1f}   {p.call:>10.4f} {p.put:>10.4f}")

    print()
    tau = 0.5
    print(f"discount_factor_difference: tau={tau} yr")
    print(f"{'t (yrs)':>8} {'DF(t)':>10} {'DF(t+tau)':>12} {'Difference':>12}")
    print("-" * 46)
    for t_yr in [0.0, 0.5, 1.0, 2.0, 5.0]:
        df_t     = exp(-df_curve.zero_rate_from_years(t_yr) * t_yr) if t_yr > 0 else 1.0
        df_t_tau = exp(-df_curve.zero_rate_from_years(t_yr + tau) * (t_yr + tau))
        diff     = df_curve.discount_factor_difference(t_yr, tau)
        print(f"{t_yr:>8.1f} {df_t:>10.6f} {df_t_tau:>12.6f} {diff:>12.6f}")

    print()
    

    
    from numerical_integration import NumericalIntegrator
    F, K, sigma, T, tau, lam = 100.0, 100.0, 0.20, 5.0, 1.0/12, 0.01

    print("Start testing the option integrand")
    ig = NumericalIntegrator(lambda _: 0.0)

    for opt in ("call", "put"):
        ig.set_composite_integrand(df_curve, F, K, sigma, T, tau, lam, option=opt)
        val = ig.gauss_legendre(T)
        print(f"composite integrand ({opt}) integrated 0..5 yr: {val:.6f}")
    print("End testing the option integrand")

    print("Start testing the option integrand using simulated curves")

    for opt in ("call", "put"):
        vals = []
        for c in curves:
            ig.set_composite_integrand(c, F, K, sigma, T, tau, lam, option=opt)
            vals.append(ig.simpson(T, 100))
        avg_val = sum(vals) / len(vals)
        print(f"composite integrand ({opt}) averaged over {len(curves)} curves: {avg_val:.6f}")

    print("End testing the option integrand using simulated curves")

    print("Start testing the swap integrand")


    print()
    lam = 0.5
    print(f"exponential_decay: lam={lam}")
    print(f"{'t':>6} {'lam*exp(-lam*t)':>18}")
    print("-" * 26)
    for t in [0.0, 0.5, 1.0, 2.0, 5.0]:
        print(f"{t:>6.1f} {exponential_decay(t, lam):>18.8f}")

    print()
    test_fixed_leg()

    print()
    leg = FixedLeg(start_date=valuation, fixed_rate=0.05, T=2.0, payment_frequency=2, notional=100.0)
    print(f"FixedLeg: rate=4%, T=2y, semi-annual, notional=100")
    print(f"{'Valuation date':<15} {'NPV':>10}")
    print("-" * 26)
    for val_date in [valuation] + leg.payment_dates():
        print(f"{str(val_date):<15} {leg.npv(val_date, df_curve):>10.4f}")

    print()
    test_float_leg()

    print()
    float_leg = FloatLeg(start_date=valuation, spread=0.005, forecast_curve=index_curve,
                         T=2.0, payment_frequency=2, notional=100.0)
    print(f"FloatLeg: spread=0.5%, T=2y, semi-annual, notional=100")
    print(f"{'Valuation date':<15} {'NPV':>10}")
    print("-" * 26)
    for val_date in [valuation] + float_leg.payment_dates():
        print(f"{str(val_date):<15} {float_leg.npv(val_date, df_curve):>10.4f}")

    print()
    test_swap()

    print()
    pay_swap = Swap(leg, float_leg, "PAY")
    rec_swap = Swap(leg, float_leg, "REC")
    print(f"Swap: fixed 4% vs float (index_curve + 0bp spread), T=2y, semi-annual, notional=100")
    print(f"{'Valuation date':<15} {'PAY NPV':>10} {'REC NPV':>10}")
    print("-" * 37)
    for val_date in [valuation] + leg.payment_dates():
        print(f"{str(val_date):<15} {pay_swap.npv(val_date, df_curve):>10.4f} "
              f"{rec_swap.npv(val_date, df_curve):>10.4f}")

    print()
    test_forward_curve()

    print()
    fwd_year_fracs = [0.0, 0.25, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0]
    fwd_rates      = [0.035, 0.038, 0.04, 0.042, 0.040, 0.045, 0.05, 0.048]
    fwd_curve = ForwardCurve(fwd_year_fracs, fwd_rates, valuation)
    print(f"ForwardCurve: {len(fwd_year_fracs)} pillars from {fwd_year_fracs[0]} to {fwd_year_fracs[-1]}y")
    fwd_query_dates = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0]
    fwd_zero_rates = fwd_curve.spot_zero_rates(fwd_query_dates)
    print(f"{'t (yrs)':>8} {'f(t)':>10} {'DF(t)':>10} {'zero rate':>10}")
    print("-" * 42)
    for t, zr in zip(fwd_query_dates, fwd_zero_rates):
        print(f"{t:>8.2f} {fwd_curve.forward_rate(t):>10.4%} {fwd_curve.calcDF(t):>10.6f} {zr:>10.4%}")

    print()
    test_swap_integrand(
        start_date=valuation,
        fixed_rate=0.04,
        spread=0.0,
        T=5.0,
        curves=curves,
        pay_frequency=2,
        pay_or_rec="REC",
    )

    print()
    tenors_sweep = [1, 2, 3, 5, 7, 10, 20, 30]
    print(f"Swap integrand sweep: fixed_rate 1%..10% (step 1%) x tenors {tenors_sweep}")
    fixed_rates_sweep = [round(0.01 * i, 2) for i in range(1, 11)]  # 0.01 .. 0.10

    sweep_table = []
    for fr in fixed_rates_sweep:
        row = []
        for T_sweep in tenors_sweep:
            avg_val, _ = test_swap_integrand(
                start_date=valuation,
                fixed_rate=fr,
                spread=0.0,
                T=float(T_sweep),
                curves=curves,
                pay_frequency=2,
                pay_or_rec="REC",
            )
            row.append(avg_val)
        sweep_table.append(row)

    print()
    print("Swap integrand sweep results (average over curves)")
    print(f"{'rate\\T':>8}" + "".join(f"{t:>10d}" for t in tenors_sweep))
    for fr, row in zip(fixed_rates_sweep, sweep_table):
        print(f"{fr:>8.2%}" + "".join(f"{v:>10.6f}" for v in row))

    print()
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    script_dir = os.path.dirname(os.path.abspath(__file__))

    results_filename = os.path.join(script_dir, f"swap_integrand_results{timestamp}.csv")
    with open(results_filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fixed_rate"] + [f"T={t}" for t in tenors_sweep])
        for fr, row in zip(fixed_rates_sweep, sweep_table):
            writer.writerow([fr] + row)
    print(f"Saved swap integrand sweep results to {results_filename}")

    latex_filename = os.path.join(script_dir, "swap_integrand_latex.tex")
    with open(latex_filename, "w") as f:
        col_spec = "l" + "r" * len(tenors_sweep)
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write(f"\\begin{{tabular}}{{{col_spec}}}\n")
        f.write("\\hline\n")
        f.write("Fixed Rate & " + " & ".join(f"T={t}y" for t in tenors_sweep) + " \\\\\n")
        f.write("\\hline\n")
        for fr, row in zip(fixed_rates_sweep, sweep_table):
            row_str = " & ".join(f"{v:.6f}" for v in row)
            f.write(f"{fr * 100:.2f}\\% & {row_str} \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Swap integrand sweep results (average over curves)}\n")
        f.write("\\label{tab:swap_integrand}\n")
        f.write("\\end{table}\n")
    print(f"Saved LaTeX table to {latex_filename}")


