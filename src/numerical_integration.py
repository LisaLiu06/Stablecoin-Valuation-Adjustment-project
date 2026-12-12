from datetime import timedelta
from math import exp, pi
from typing import Callable, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from discount_factor import DiscountFactor, Swap


# ----------------------------------------------------------------------
# Integrand
# ----------------------------------------------------------------------

class Integrand:
    """
    Wraps a callable f(x: float) -> float and supports composition.

    Factory methods
    ---------------
    Integrand.constant(c)              f(x) = c
    Integrand.power(n)                 f(x) = x^n
    Integrand.polynomial(a0, a1, ...)  f(x) = a0 + a1*x + a2*x^2 + ...
    Integrand.exponential(rate)        f(x) = exp(rate * x)
    Integrand.piecewise(bps, funcs)    piecewise-defined over breakpoints

    Operators
    ---------
    f + g,  f - g,  f * g,  scalar * f,  f / scalar,  -f
    """

    def __init__(self, f: Callable[[float], float]) -> None:
        self._f = f

    # --- evaluation ---

    def __call__(self, x: float) -> float:
        return self._f(x)

    # --- arithmetic operators ---

    def __add__(self, other: "IntegrandLike") -> "Integrand":
        g = _wrap(other)
        return Integrand(lambda x, s=self, g=g: s(x) + g(x))

    def __radd__(self, other: "IntegrandLike") -> "Integrand":
        return self.__add__(other)

    def __sub__(self, other: "IntegrandLike") -> "Integrand":
        g = _wrap(other)
        return Integrand(lambda x, s=self, g=g: s(x) - g(x))

    def __rsub__(self, other: "IntegrandLike") -> "Integrand":
        g = _wrap(other)
        return Integrand(lambda x, s=self, g=g: g(x) - s(x))

    def __mul__(self, other: "IntegrandLike") -> "Integrand":
        g = _wrap(other)
        return Integrand(lambda x, s=self, g=g: s(x) * g(x))

    def __rmul__(self, other: "IntegrandLike") -> "Integrand":
        return self.__mul__(other)

    def __truediv__(self, scalar: float) -> "Integrand":
        return Integrand(lambda x, s=self, sc=scalar: s(x) / sc)

    def __neg__(self) -> "Integrand":
        return Integrand(lambda x, s=self: -s(x))

    # --- factory methods ---

    @classmethod
    def from_func(cls, f: Callable[[float], float]) -> "Integrand":
        """Wrap any plain callable."""
        return cls(f)

    @classmethod
    def constant(cls, c: float) -> "Integrand":
        """f(x) = c"""
        return cls(lambda _, c=c: c)

    @classmethod
    def power(cls, n: float) -> "Integrand":
        """f(x) = x^n"""
        return cls(lambda x, n=n: x ** n)

    @classmethod
    def polynomial(cls, *coeffs: float) -> "Integrand":
        """
        f(x) = coeffs[0] + coeffs[1]*x + coeffs[2]*x^2 + ...
        Example: Integrand.polynomial(1, 0, 3) -> 1 + 3x^2
        """
        def _poly(x: float, cs: tuple = coeffs) -> float:
            return sum(c * x ** i for i, c in enumerate(cs))
        return cls(_poly)

    @classmethod
    def exponential(cls, rate: float = 1.0) -> "Integrand":
        """f(x) = exp(rate * x)"""
        return cls(lambda x, r=rate: exp(r * x))

    @classmethod
    def piecewise(
        cls,
        breakpoints: list[float],
        funcs: list[Callable[[float], float]],
    ) -> "Integrand":
        """
        Piecewise function defined by breakpoints b0 < b1 < ... < b_{n-1}
        and len(breakpoints)+1 callables:
          funcs[0]  for x <  b0
          funcs[1]  for b0 <= x < b1
          ...
          funcs[-1] for x >= b_{n-1}
        """
        if len(funcs) != len(breakpoints) + 1:
            raise ValueError("need len(breakpoints)+1 functions")

        def _pw(x: float, bps: list = breakpoints, fs: list = funcs) -> float:
            for i, bp in enumerate(bps):
                if x < bp:
                    return fs[i](x)
            return fs[-1](x)

        return cls(_pw)


IntegrandLike = Union[Integrand, float]


def _wrap(obj: IntegrandLike) -> Integrand:
    """Coerce a scalar or Integrand to Integrand."""
    if isinstance(obj, Integrand):
        return obj
    return Integrand.constant(float(obj))


# ----------------------------------------------------------------------
# NumericalIntegrator
# ----------------------------------------------------------------------

class NumericalIntegrator:
    """
    Integrates an Integrand (or any callable) from 0 to T.

    Methods
    -------
    trapezoidal(T, n)         O(h^2)
    simpson(T, n)             O(h^4), n must be even
    gauss_legendre(T, n_pts)  spectral, n_pts in {5, 10}
    set_integrand(f)          swap the integrand after construction
    """

    _GL: dict[int, tuple[list[float], list[float]]] = {
        5: (
            [0.0,
             -0.5384693101056831,  0.5384693101056831,
             -0.9061798459386640,  0.9061798459386640],
            [0.5688888888888889,
              0.4786286704993665,  0.4786286704993665,
              0.2369268850561891,  0.2369268850561891],
        ),
        10: (
            [-0.9739065285171717,  0.9739065285171717,
             -0.8650633666889845,  0.8650633666889845,
             -0.6794095682990244,  0.6794095682990244,
             -0.4333953941292472,  0.4333953941292472,
             -0.1488743389816312,  0.1488743389816312],
            [ 0.0666713443086881,  0.0666713443086881,
              0.1494513491505806,  0.1494513491505806,
              0.2190863625159820,  0.2190863625159820,
              0.2692667193099963,  0.2692667193099963,
              0.2955242247147529,  0.2955242247147529],
        ),
    }

    def __init__(self, f: Union[Integrand, Callable[[float], float]]) -> None:
        self.set_integrand(f)

    def set_integrand(self, f: Union[Integrand, Callable[[float], float]]) -> None:
        """Replace the current integrand. Accepts Integrand or plain callable."""
        self._f: Integrand = f if isinstance(f, Integrand) else Integrand(f)

    def set_composite_integrand(
        self,
        df_curve: "DiscountFactor",
        F: float,
        K: float,
        sigma: float,
        T: float,
        tau: float,
        lam: float,
        option: str = "call",
    ) -> None:
        """
        Build and set the composite integrand:

            f(t) = BS(t) * DF_diff(t) * ExpDecay(t)

        where
            BS(t)      = Black-Scholes call/put price for an option expiring
                         at T, valued at time t, with r = df_curve.zero_rate_from_years(t)
            DF_diff(t) = df_curve.discount_factor_difference(t, tau)
            ExpDecay(t)= lam * exp(-lam * t)

        Parameters
        ----------
        df_curve : DiscountFactor  zero-rate curve
        F        : forward price
        K        : strike price
        sigma    : annualised volatility
        T        : option expiry time, in years
        tau      : tenor for DF difference (> 0)
        lam      : exponential decay rate (> 0)
        option   : 'call' or 'put'
        """
        from discount_factor import black_scholes, exponential_decay  # lazy import

        if option not in ("call", "put"):
            raise ValueError("option must be 'call' or 'put'")

        def _composite(t: float,
                        _df=df_curve, _F=F, _K=K, _s=sigma, _T=T,
                        _tau=tau, _lam=lam, _opt=option) -> float:
            r     = _df.zero_rate_from_years(t)
            bs    = black_scholes(F=_F, K=_K, r=r, sigma=_s, T=_T, t=t)
            price = bs.call if _opt == "call" else bs.put
            dfd   = _df.discount_factor_difference(t, _tau)
            ed    = exponential_decay(t, _lam)
            return price * dfd * ed

        self.set_integrand(_composite)

    def set_swap_npv_integrand(
        self,
        swap: "Swap",
        discount_curve: "DiscountFactor",
        tau: float,
        lam: float,
    ) -> None:
        """
        Build and set the composite integrand:

            f(t) = max(swap.npv(t), 0) * DF_diff(t) * ExpDecay(t)

        where t is years from discount_curve.origin_date(), converted
        internally into a valuation date; swap NPV is floored at 0.

        Parameters
        ----------
        swap           : Swap  instrument to value
        discount_curve : DiscountFactor  curve used both for the swap's
                         floating-leg discounting/forecasting anchor date
                         and for DF_diff(t)
        tau            : tenor for DF difference (> 0)
        lam            : exponential decay rate (> 0)
        """
        from discount_factor import exponential_decay  # lazy import

        def _swap_composite(t: float, _swap=swap, _dc=discount_curve,
                             _tau=tau, _lam=lam) -> float:
            valuation_date = _dc.origin_date() + timedelta(days=round(t * 365.0))
            npv = max(_swap.npv(valuation_date, _dc), 0.0)
            dfd = _dc.discount_factor_difference(t, _tau)
            ed  = exponential_decay(t, _lam)
            return npv * dfd * ed

        self.set_integrand(_swap_composite)

    # ------------------------------------------------------------------
    # Integration methods
    # ------------------------------------------------------------------

    def trapezoidal(self, T: float, n: int = 1000) -> float:
        """Composite trapezoidal rule. Error ~ O(h^2), h = T/n."""
        self._validate(T, n)
        h = T / n
        total = 0.5 * (self._f(0.0) + self._f(T))
        for i in range(1, n):
            total += self._f(i * h)
        return total * h

    def simpson(self, T: float, n: int = 1000) -> float:
        """Composite Simpson's 1/3 rule. Error ~ O(h^4), n must be even."""
        self._validate(T, n)
        if n % 2 != 0:
            raise ValueError("n must be even for Simpson's rule")
        h = T / n
        total = self._f(0.0) + self._f(T)
        for i in range(1, n):
            total += (4 if i % 2 != 0 else 2) * self._f(i * h)
        return total * h / 3.0

    def gauss_legendre(self, T: float, n_points: int = 10) -> float:
        """Gauss-Legendre quadrature on [0, T]. Supported n_points: 5, 10."""
        if T < 0:
            raise ValueError("T must be >= 0")
        if n_points not in self._GL:
            raise ValueError(f"n_points must be one of {sorted(self._GL)}")
        nodes, weights = self._GL[n_points]
        mid = half = T / 2.0
        total = sum(w * self._f(mid + half * x) for x, w in zip(nodes, weights))
        return half * total

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(T: float, n: int) -> None:
        if T < 0:
            raise ValueError("T must be >= 0")
        if n < 1:
            raise ValueError("n must be >= 1")


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------

def _test_all() -> None:
    from math import sin

    TOL = 1e-6
    ig = NumericalIntegrator(Integrand.constant(0))  # placeholder

    # --- factory: power ---
    ig.set_integrand(Integrand.power(2))              # x^2, exact = 1/3
    assert abs(ig.gauss_legendre(1.0) - 1 / 3) < TOL

    # --- factory: polynomial ---
    ig.set_integrand(Integrand.polynomial(0, 0, 1))   # 0 + 0x + 1x^2 = x^2
    assert abs(ig.simpson(1.0, 1000) - 1 / 3) < TOL

    # --- factory: exponential ---
    ig.set_integrand(Integrand.exponential(1.0))      # e^x, exact = e-1
    assert abs(ig.gauss_legendre(1.0) - (exp(1) - 1)) < TOL

    # --- factory: constant ---
    ig.set_integrand(Integrand.constant(3.0))         # 3, exact = 3*T
    assert abs(ig.simpson(2.0, 100) - 6.0) < TOL

    # --- factory: piecewise ---
    # f(x) = 0 for x<1, 1 for x>=1  →  integral on [0,2] = 1
    pw = Integrand.piecewise([1.0], [lambda _: 0.0, lambda _: 1.0])
    ig.set_integrand(pw)
    # jump discontinuity → O(h) error at breakpoint, so tolerance is relaxed
    assert abs(ig.trapezoidal(2.0, 10_000) - 1.0) < 1e-3

    # --- operator: scalar * f ---
    f = 2.0 * Integrand.power(1)                      # 2x, exact on [0,1] = 1
    ig.set_integrand(f)
    assert abs(ig.gauss_legendre(1.0) - 1.0) < TOL

    # --- operator: f + g ---
    f = Integrand.power(2) + Integrand.exponential()  # x^2 + e^x
    ig.set_integrand(f)
    exact = 1 / 3 + (exp(1) - 1)
    assert abs(ig.gauss_legendre(1.0) - exact) < TOL

    # --- operator: f * g ---
    f = Integrand.constant(2.0) * Integrand.power(2)  # 2x^2, exact = 2/3
    ig.set_integrand(f)
    assert abs(ig.gauss_legendre(1.0) - 2 / 3) < TOL

    # --- plain callable still accepted ---
    ig.set_integrand(sin)
    assert abs(ig.gauss_legendre(pi) - 2.0) < 1e-8

    # --- composite integrand ---
    from datetime import date
    from discount_factor import DiscountFactor

    curve = DiscountFactor(
        [date(2026, 1, 1), date(2027, 1, 1), date(2031, 1, 1), date(2036, 1, 1)],
        [0.04, 0.045, 0.05, 0.055],
    )
    F, K, sigma, T, tau, lam = 100.0, 100.0, 0.20, 10.0, 0.5, 0.3

    # ATM call == ATM put (same BS price) => integrals must be equal
    ig.set_composite_integrand(curve, F, K, sigma, T, tau, lam, option="call")
    call_gl = ig.gauss_legendre(5.0)

    ig.set_composite_integrand(curve, F, K, sigma, T, tau, lam, option="put")
    put_gl = ig.gauss_legendre(5.0)

    assert abs(call_gl - put_gl) < 1e-8, "ATM call/put integrals must be equal"

    # Result must be positive (all three factor are positive for t > 0)
    assert call_gl > 0, "composite integral must be positive"

    # Simpson convergence: halving the step count should reduce error by ~16x (O(h^4))
    ig.set_composite_integrand(curve, F, K, sigma, T, tau, lam, option="call")
    simp_2k  = ig.simpson(5.0, 2000)
    simp_10k = ig.simpson(5.0, 10000)
    assert abs(simp_2k - simp_10k) / simp_10k < 1e-5, "Simpson convergence check"

    # GL and Simpson should agree within GL's accuracy on this non-polynomial integrand
    assert abs(simp_10k - call_gl) / simp_10k < 1e-2, "GL vs Simpson sanity check"

    # --- swap NPV integrand (REC swap, matching discount_factor.test_swap) ---
    from discount_factor import FixedLeg, FloatLeg, Swap

    swap_start = date(2026, 1, 1)
    forecast_curve = DiscountFactor([swap_start], [0.03])
    discount_curve = DiscountFactor([swap_start], [0.05])
    fixed_leg = FixedLeg(start_date=swap_start, fixed_rate=0.04, T=2.0,
                         payment_frequency=2, notional=100.0)
    float_leg = FloatLeg(start_date=swap_start, spread=0.01, forecast_curve=forecast_curve,
                         T=2.0, payment_frequency=2, notional=100.0)
    rec_swap = Swap(fixed_leg, float_leg, "REC")

    swap_tau, swap_lam = 0.5, 0.3
    ig.set_swap_npv_integrand(rec_swap, discount_curve, swap_tau, swap_lam)
    swap_gl   = ig.gauss_legendre(2.0)
    swap_simp = ig.simpson(2.0, 2000)

    # Floored-NPV integrand is non-negative everywhere => integral >= 0
    assert swap_gl >= 0.0, "swap NPV integral must be non-negative"

    # GL and Simpson should agree closely
    assert abs(swap_simp - swap_gl) / max(abs(swap_simp), 1e-12) < 1e-2, \
        "GL vs Simpson sanity check for swap NPV integrand"

    print("All tests passed.")


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------

if __name__ == "__main__":
    _test_all()

    print()
    print(f"{'Integrand':<22} {'T':>5}  {'Exact':>12} {'Simpson':>12} {'Gauss-L':>12}")
    print("-" * 70)

    cases = [
        ("polynomial 1+2x+3x^2",
         Integrand.polynomial(1, 2, 3),          # 1 + 2x + 3x^2
         1.0, 1 + 1 + 1),                        # exact = 3
        ("exponential rate=0.5",
         Integrand.exponential(0.5),
         2.0, (exp(1.0) - 1) * 2),               # 2*(e^0.5-1)*2 ... let integrator tell us
        ("2 * x^3",
         2.0 * Integrand.power(3),
         1.0, 0.5),
        ("piecewise: 0|x<1, x|x>=1",
         Integrand.piecewise([1.0], [lambda _: 0.0, lambda x: x]),
         2.0, 1.5),
        ("(x^2 + 1) * e^x",
         (Integrand.power(2) + Integrand.constant(1)) * Integrand.exponential(),
         1.0, None),                              # no simple closed form
    ]

    ig = NumericalIntegrator(Integrand.constant(0))
    for name, f, T, exact in cases:
        ig.set_integrand(f)
        simp = ig.simpson(T, 2000)
        gl   = ig.gauss_legendre(T)
        exact_str = f"{exact:>12.8f}" if exact is not None else f"{'~'+f'{gl:.6f}':>12}"
        print(f"{name:<22} {T:>5.1f}  {exact_str} {simp:>12.8f} {gl:>12.8f}")

    # ------------------------------------------------------------------
    # Composite integrand demo
    # ------------------------------------------------------------------
    from datetime import date
    from discount_factor import DiscountFactor

    print()
    print("Composite integrand: BS(t) * DF_diff(t) * ExpDecay(t)")
    curve = DiscountFactor(
        [date(2026, 7, 4), date(2027, 7, 4), date(2028, 7, 4),
         date(2031, 7, 4), date(2036, 7, 4)],
        [0.045, 0.047, 0.049, 0.052, 0.055],
    )




    T_max = 5.0
    F, K, sigma, T, tau, lam = 100.0, 100.0, 0.20, 10.0, 0.5, 0.3

    print(f"  F={F}, K={K}, sigma={sigma}, T={T}, tau={tau}, lam={lam}, T_max={T_max}")
    print(f"  {'option':<6} {'Trapezoid':>12} {'Simpson':>12} {'Gauss-L':>12}")
    print("  " + "-" * 44)
    for opt in ("call", "put"):
        ig.set_composite_integrand(curve, F, K, sigma, T, tau, lam, option=opt)
        trap = ig.trapezoidal(T_max, 2000)
        simp = ig.simpson(T_max, 2000)
        gl   = ig.gauss_legendre(T_max)
        print(f"  {opt:<6} {trap:>12.6f} {simp:>12.6f} {gl:>12.6f}")

    print()
    print(f"  Pointwise breakdown (call, t in [0.5 .. {T_max}])")
    ig.set_composite_integrand(curve, F, K, sigma, T, tau, lam, option="call")
    from discount_factor import black_scholes, exponential_decay
    print(f"  {'t':>5} {'BS call':>10} {'DF diff':>10} {'ExpDecay':>10} {'Product':>10}")
    print("  " + "-" * 50)
    for t in [0.5, 1.0, 2.0, 3.0, 5.0]:
        r   = curve.zero_rate_from_years(t)
        bs  = black_scholes(F=F, K=K, r=r, sigma=sigma, T=T, t=t).call
        dfd = curve.discount_factor_difference(t, tau)
        ed  = exponential_decay(t, lam)
        print(f"  {t:>5.1f} {bs:>10.5f} {dfd:>10.5f} {ed:>10.5f} {bs*dfd*ed:>10.5f}")

    # ------------------------------------------------------------------
    # Swap NPV integrand demo
    # ------------------------------------------------------------------
    from discount_factor import FixedLeg, FloatLeg, Swap

    print()
    print("Swap NPV integrand: max(swap.npv(t), 0) * DF_diff(t) * ExpDecay(t)")
    swap_start = date(2026, 1, 1)
    #forecast_curve = DiscountFactor([swap_start], [0.03])

    dates_fl2 = [0, 0.25, 1, 2, 3, 5, 10, 30]
    zero_rates2 = [0.035, 0.038, 0.04, 0.042, 0.040, 0.045, 0.05, 0.048]  # e.g. 3.5 % … 5 %
    forecast_curve  = DiscountFactor.from_year_fractions(dates_fl2, zero_rates2, swap_start)

    discount_curve = DiscountFactor([swap_start], [0.04])

    Tenor = 5.0
    fixed_leg = FixedLeg(start_date=swap_start, fixed_rate=0.05, T=Tenor,
                         payment_frequency=2, notional=100.0)
    float_leg = FloatLeg(start_date=swap_start, spread=0.0, forecast_curve=forecast_curve,
                         T=Tenor, payment_frequency=2, notional=100.0)
    rec_swap = Swap(fixed_leg, float_leg, "REC")
    swap_T_max, swap_tau, swap_lam = Tenor, 0.5, 0.3

    print(f"  fixed_rate=4%, float=index(3%)+0.5%, T={swap_T_max}, tau={swap_tau}, lam={swap_lam}")
    ig.set_swap_npv_integrand(rec_swap, discount_curve, swap_tau, swap_lam)
    trap = ig.trapezoidal(swap_T_max, 2000)
    simp = ig.simpson(swap_T_max, 2000)
    gl   = ig.gauss_legendre(swap_T_max)
    print(f"  {'Trapezoid':>12} {'Simpson':>12} {'Gauss-L':>12}")
    print("  " + "-" * 38)
    print(f"  {trap:>12.6f} {simp:>12.6f} {gl:>12.6f}")








    print()
    print(f"  Pointwise breakdown (t in [0.25 .. {swap_T_max}])")
    print(f"  {'t':>5} {'REC NPV':>10} {'NPV+':>10} {'DF diff':>10} {'ExpDecay':>10} {'Product':>10}")
    print("  " + "-" * 60)
    for t in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
        val_date = discount_curve.origin_date() + timedelta(days=round(t * 365.0))
        npv      = rec_swap.npv(val_date, discount_curve)
        npv_pos  = max(npv, 0.0)
        dfd      = discount_curve.discount_factor_difference(t, swap_tau)
        ed       = exponential_decay(t, swap_lam)
        print(f"  {t:>5.2f} {npv:>10.5f} {npv_pos:>10.5f} {dfd:>10.5f} {ed:>10.5f} "
              f"{npv_pos*dfd*ed:>10.5f}")
