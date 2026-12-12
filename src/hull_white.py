import csv
import random
from math import exp, sqrt
from typing import Optional, TYPE_CHECKING

# Help static analyzers recognize matplotlib when available without
# forcing an import at runtime in environments where it's not installed.
if TYPE_CHECKING:
    import matplotlib.pyplot as plt  # pragma: no cover

from discount_factor import ForwardCurve


def instantaneous_forward(curve: ForwardCurve, t: float) -> float:
    """f(0, t): the curve's own forward rate, read directly (no approximation needed)."""
    return curve.forward_rate(t)


def _forward_slope(curve: ForwardCurve, t: float, bump: float = 1e-4) -> float:
    """df(0, t)/dt, estimated by central finite difference of the forward rate."""
    t_lo = max(t - bump, 0.0)
    t_hi = t + bump
    return (curve.forward_rate(t_hi) - curve.forward_rate(t_lo)) / (t_hi - t_lo)


def realized_zero_rate_curve(short_rates: list[float], dt: float) -> list[float]:
    """
    Realized zero rate curve R(t_k) = (1/t_k) * integral_0^{t_k} r(s) ds
    along a single short-rate path, via the trapezoidal rule.

    R(0) is defined as the path's starting short rate r(0).
    """
    zr = [short_rates[0]]
    cum = 0.0
    for k in range(1, len(short_rates)):
        cum += 0.5 * (short_rates[k - 1] + short_rates[k]) * dt
        zr.append(cum / (k * dt))
    return zr


class HullWhite1F:
    """
    One-factor Hull-White short rate model:

        dr(t) = [theta(t) - a * r(t)] dt + sigma dW(t)

    theta(t) is fitted to the initial discount curve so the model
    reprices it exactly in expectation:

        theta(t) = df(0,t)/dt + a*f(0,t) + sigma^2/(2a) * (1 - exp(-2*a*t))

    where f(0,t) is the curve's instantaneous forward rate.
    """

    def __init__(self, curve: ForwardCurve, a: float, sigma: float):
        if a <= 0:
            raise ValueError("a (mean reversion speed) must be positive")
        if sigma <= 0:
            raise ValueError("sigma (volatility) must be positive")

        self.curve = curve
        self.a = a
        self.sigma = sigma
        self.r0 = instantaneous_forward(curve, 0.0)

    def theta(self, t: float) -> float:
        """Drift-fitting function theta(t)."""
        f     = instantaneous_forward(self.curve, t)
        df_dt = _forward_slope(self.curve, t)
        return df_dt + self.a * f + (self.sigma ** 2 / (2 * self.a)) * (1 - exp(-2 * self.a * t))

    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> tuple[list[list[float]], list[float], list[list[float]]]:
        """
        Monte Carlo simulation of short rate paths via Euler-Maruyama.

        Returns
        -------
        paths              : n_paths lists of n_steps+1 short rates sampled
                             at t = 0, dt, 2*dt, ..., T
        zero_rates         : the curve's zero rate at each of those same
                             time points (deterministic, shared across all
                             paths)
        zero_rate_curves   : n_paths realized zero rate curves, one per
                             path, derived from that path's short rates via
                             realized_zero_rate_curve
        """
        if T <= 0:
            raise ValueError("T must be positive")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if n_paths <= 0:
            raise ValueError("n_paths must be positive")

        rng = random.Random(seed)
        dt = T / n_steps
        sqrt_dt = sqrt(dt)

        paths = []
        for _ in range(n_paths):
            r = self.r0
            path = [r]
            for i in range(n_steps):
                t = i * dt
                dr = (self.theta(t) - self.a * r) * dt + self.sigma * sqrt_dt * rng.gauss(0.0, 1.0)
                r += dr
                path.append(r)
            paths.append(path)

        zero_rates = self.curve.spot_zero_rates([i * dt for i in range(n_steps + 1)])
        zero_rate_curves = [realized_zero_rate_curve(path, dt) for path in paths]
        return paths, zero_rates, zero_rate_curves

    def save_simulated_paths(
        self,
        filename: str,
        T: float,
        n_steps: int,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> None:
        """
        Run simulate() and write the resulting paths to a CSV file, one
        row per time step: t, zero_rate, path_0, path_1, ..., path_{n-1}.
        """
        paths, zero_rates, _zero_rate_curves = self.simulate(T, n_steps, n_paths, seed=seed)
        dt = T / n_steps

        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "zero_rate"] + [f"path_{i}" for i in range(n_paths)])
            for k in range(n_steps + 1):
                t = k * dt
                writer.writerow([t, zero_rates[k]] + [paths[i][k] for i in range(n_paths)])


def test_hull_white() -> None:
    """Regression tests for HullWhite1F against a flat discount curve."""
    from datetime import date

    TOL = 1e-6
    flat_rate = 0.05
    curve = ForwardCurve([0.0], [flat_rate], date(2026, 1, 1))
    a, sigma = 0.1, 0.01

    # --- instantaneous_forward recovers the flat rate everywhere ---
    for t in [0.0, 0.5, 1.0, 5.0, 10.0]:
        f = instantaneous_forward(curve, t)
        assert abs(f - flat_rate) < TOL, f"forward rate off at t={t}: {f:.6f}"

    # --- theta(t) matches the closed-form value for a flat curve ---
    # (df/dt = 0 for a flat curve, so theta(t) = a*r + sigma^2/(2a)*(1-exp(-2at)))
    model = HullWhite1F(curve, a, sigma)
    for t in [0.0, 1.0, 5.0]:
        expected = a * flat_rate + (sigma ** 2 / (2 * a)) * (1 - exp(-2 * a * t))
        assert abs(model.theta(t) - expected) < 1e-4, f"theta mismatch at t={t}"

    # --- r0 matches the flat rate ---
    assert abs(model.r0 - flat_rate) < TOL, "r0 should equal the flat short rate"

    # --- Invalid parameters rejected ---
    try:
        HullWhite1F(curve, a=0.0, sigma=sigma)
        assert False, "expected ValueError for non-positive a"
    except ValueError:
        pass
    try:
        HullWhite1F(curve, a=a, sigma=0.0)
        assert False, "expected ValueError for non-positive sigma"
    except ValueError:
        pass

    # --- Monte Carlo: paths start at r0 ---
    T, n_steps, n_paths = 5.0, 250, 5000
    paths, zero_rates, zero_rate_curves = model.simulate(T, n_steps, n_paths, seed=42)
    assert len(paths) == n_paths, "unexpected number of paths"
    assert len(paths[0]) == n_steps + 1, "unexpected number of steps per path"
    assert abs(paths[0][0] - flat_rate) < TOL

    # --- Monte Carlo: zero rates match the flat curve at every time point ---
    assert len(zero_rates) == n_steps + 1, "unexpected number of zero rates"
    assert all(abs(r - flat_rate) < TOL for r in zero_rates), "zero rates should equal the flat rate"

    # --- Monte Carlo: E[r(T)] converges to f(0,T) == flat_rate ---
    r_T = [p[-1] for p in paths]
    mean_r_T = sum(r_T) / n_paths
    assert abs(mean_r_T - flat_rate) < 0.005, f"MC mean off: {mean_r_T:.6f} vs {flat_rate}"

    # --- Paths are stochastic, not identical ---
    assert len({round(v, 8) for v in r_T}) > 1, "paths should not be identical"

    # --- Per-path realized zero rate curves: one per path, matching simulate()'s own helper ---
    assert len(zero_rate_curves) == n_paths, "unexpected number of zero rate curves"
    assert len(zero_rate_curves[0]) == n_steps + 1, "unexpected number of steps per zero rate curve"
    dt = T / n_steps
    for i in range(5):
        assert zero_rate_curves[i] == realized_zero_rate_curve(paths[i], dt), \
            f"zero rate curve {i} does not match realized_zero_rate_curve"

    # --- Mean realized zero rate at T converges to f(0,T) == flat_rate, like r_T ---
    R_T = [c[-1] for c in zero_rate_curves]
    mean_R_T = sum(R_T) / n_paths
    assert abs(mean_R_T - flat_rate) < 0.005, f"MC mean zero rate off: {mean_R_T:.6f} vs {flat_rate}"

    print("All Hull-White tests passed.")


def test_save_simulated_paths() -> None:
    """Regression tests for HullWhite1F.save_simulated_paths."""
    import os
    import tempfile
    from datetime import date

    flat_rate = 0.05
    curve = ForwardCurve([0.0], [flat_rate], date(2026, 1, 1))
    model = HullWhite1F(curve, a=0.1, sigma=0.01)

    T, n_steps, n_paths = 1.0, 4, 3
    fd, filename = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        model.save_simulated_paths(filename, T, n_steps, n_paths, seed=1)

        with open(filename, newline="") as f:
            rows = list(csv.reader(f))

        # --- header ---
        header = rows[0]
        assert header == ["t", "zero_rate"] + [f"path_{i}" for i in range(n_paths)], \
            f"unexpected header: {header}"

        # --- one row per time step, plus header ---
        assert len(rows) == n_steps + 2, f"unexpected row count: {len(rows)}"

        # --- file content matches a fresh simulate() call with the same seed ---
        paths, zero_rates, _zero_rate_curves = model.simulate(T, n_steps, n_paths, seed=1)
        dt = T / n_steps
        for k, row in enumerate(rows[1:]):
            t, zr, *path_vals = row
            assert abs(float(t) - k * dt) < 1e-9, f"t mismatch at step {k}"
            assert abs(float(zr) - zero_rates[k]) < 1e-9, f"zero_rate mismatch at step {k}"
            for i, v in enumerate(path_vals):
                assert abs(float(v) - paths[i][k]) < 1e-9, f"path {i} mismatch at step {k}"
    finally:
        print("saving temporary file: {filename}".format(filename=filename))
        #os.remove(filename)

    print("All save_simulated_paths tests passed.")


# ----------------------------------------------------------------------
# Quick demo
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from datetime import date

    #test_hull_white()
    #test_save_simulated_paths()


    swap_start = date(2026, 1, 1)
    dates_fl2 = [0, 0.25, 1, 2, 3, 5, 10, 30]
    zero_rates2 = [0.035, 0.038, 0.04, 0.042, 0.040, 0.045, 0.05, 0.048]  # e.g. 3.5 % … 5 %
    #forecast_curve  = ForwardCurve(dates_fl2, zero_rates2, swap_start)

    dates_fl1 = [0, 0.25, 1, 2, 3, 5, 10, 30]
    zero_rates1 = [0.035, 0.038, 0.04, 0.042, 0.040, 0.045, 0.05, 0.048]  # e.g. 3.5 % … 5 %
    curve  = ForwardCurve(dates_fl1, zero_rates1, swap_start)


    df_curve  = ForwardCurve.from_zero_rates(dates_fl1, zero_rates1, swap_start)
    #add a test of df curve by outputting the zero rates from the df curve and comparing to the original zero rates
    print("Testing ForwardCurve.from_zero_rates:")
    for t, zr in zip(dates_fl1, zero_rates1):
        computed_zr = df_curve.spot_zero_rates([t])[0]
        print(f"t={t:.2f}, original zero rate={zr:.4%}, computed zero rate from df curve={computed_zr:.4%}")
        assert abs(computed_zr - zr) < 1e-6, f"Mismatch at t={t}: {computed_zr} vs {zr}"

    forecast_curve  = ForwardCurve.from_zero_rates(dates_fl2, zero_rates2, swap_start)

    a, sigma = 0.1, 0.015
    model = HullWhite1F(curve, a, sigma)

    print()
    print(f"Hull-White 1F: a={a}, sigma={sigma}, r0={model.r0:.4%}")
    print(f"{'t':>5} {'zero rate':>10} {'f(0,t)':>10} {'theta(t)':>10}")
    print("-" * 39)
    for t in [0.0, 1.0, 2.0, 5.0, 10.0]:
        print(f"{t:>5.1f} {curve.spot_zero_rates([t])[0]:>10.4%} "
              f"{instantaneous_forward(curve, t):>10.4%} {model.theta(t):>10.6f}")

    print()
    T, n_steps, n_paths = 10.0, 500, 200
    paths, zero_rates, zero_rate_curves = model.simulate(T, n_steps, n_paths, seed=7)
    print(f"Monte Carlo: {n_paths} paths, {n_steps} steps, T={T}")
    print(f"{'t':>5} {'zero rate':>12} {'mean r(t)':>12} {'std r(t)':>12}")
    print("-" * 45)
    for k in [0, n_steps // 10, n_steps // 2, n_steps]:
        t = k * T / n_steps
        vals = [p[k] for p in paths]
        mean = sum(vals) / n_paths
        var  = sum((v - mean) ** 2 for v in vals) / n_paths
        print(f"{t:>5.1f} {zero_rates[k]:>12.4%} {mean:>12.4%} {var ** 0.5:>12.4%}")

    print()
    output_file = "discount_curve_paths.csv"
    model.save_simulated_paths(output_file, T, n_steps, n_paths, seed=7)
    print(f"Saved {n_paths} simulated paths ({n_steps + 1} steps each) to {output_file}")

    model_fc = HullWhite1F(forecast_curve, a, sigma)

    print()
    T, n_steps, n_paths = 10.0, 500, 200
    paths_fc, zero_rates_fc, zero_rate_curves_fc = model_fc.simulate(T, n_steps, n_paths, seed=7)
    print(f"Monte Carlo (forecast_curve): {n_paths} paths, {n_steps} steps, T={T}")
    print(f"{'t':>5} {'zero rate':>12} {'mean r(t)':>12} {'std r(t)':>12}")
    print("-" * 45)
    for k in [0, n_steps // 10, n_steps // 2, n_steps]:
        t = k * T / n_steps
        vals = [p[k] for p in paths_fc]
        mean = sum(vals) / n_paths
        var  = sum((v - mean) ** 2 for v in vals) / n_paths
        print(f"{t:>5.1f} {zero_rates_fc[k]:>12.4%} {mean:>12.4%} {var ** 0.5:>12.4%}")

    print()
    output_file_fc = "forecast_curve_paths.csv"
    model_fc.save_simulated_paths(output_file_fc, T, n_steps, n_paths, seed=7)
    print(f"Saved {n_paths} simulated paths ({n_steps + 1} steps each) to {output_file_fc}")
    

    print()
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    if plt is None:
        print("matplotlib not installed; skipping plot.")
    else:
        with open(output_file, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            n_file_paths = len(header) - 2
            ts = []
            path_cols = [[] for _ in range(n_file_paths)]
            for row in reader:
                ts.append(float(row[0]))
                for i in range(n_file_paths):
                    path_cols[i].append(float(row[2 + i]))

        max_paths_to_plot = 50
        fig, ax = plt.subplots(figsize=(9, 5))
        for i in range(min(max_paths_to_plot, n_file_paths)):
            ax.plot(ts, path_cols[i], linewidth=0.6, alpha=0.5)
        ax.set_xlabel("t (years)")
        ax.set_ylabel("short rate")
        ax.set_title(
            f"Hull-White 1F simulated short rate paths "
            f"({min(max_paths_to_plot, n_file_paths)} of {n_file_paths} shown)"
        )
        plot_file = "hull_white_paths.png"
        fig.savefig(plot_file, dpi=150)
        print(f"Saved plot of simulated paths to {plot_file}")

        with open(output_file, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            ts_zr = []
            zrs = []
            for row in reader:
                ts_zr.append(float(row[0]))
                zrs.append(float(row[1]))

        fig_zr, ax_zr = plt.subplots(figsize=(9, 5))
        ax_zr.plot(ts_zr, zrs, linewidth=1.5)
        ax_zr.set_xlabel("t (years)")
        ax_zr.set_ylabel("zero rate")
        ax_zr.set_title("Zero rate curve used in the Hull-White simulation")
        zr_plot_file = "hull_white_zero_rates.png"
        fig_zr.savefig(zr_plot_file, dpi=150)
        print(f"Saved zero rate curve plot to {zr_plot_file}")

        dt = ts[1] - ts[0]
        fig_szr, ax_szr = plt.subplots(figsize=(9, 5))
        for i in range(n_file_paths):
            ax_szr.plot(ts, realized_zero_rate_curve(path_cols[i], dt), linewidth=0.4, alpha=0.3)
        ax_szr.set_xlabel("t (years)")
        ax_szr.set_ylabel("realized zero rate")
        ax_szr.set_title(f"Hull-White 1F simulated zero rate curves per path (all {n_file_paths} shown)")
        szr_plot_file = "hull_white_simulated_zero_rates.png"
        fig_szr.savefig(szr_plot_file, dpi=150)
        print(f"Saved plot of simulated zero rate curves to {szr_plot_file}")

