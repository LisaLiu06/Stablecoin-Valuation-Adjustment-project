#pragma once

#include <optional>
#include <string>
#include <vector>

#include "discount_factor.h"

// f(0, t): the curve's own forward rate, read directly (no approximation needed).
double instantaneousForward(const ForwardCurve& curve, double t);

// Realized zero rate curve R(t_k) = (1/t_k) * integral_0^{t_k} r(s) ds
// along a single short-rate path, via the trapezoidal rule. R(0) is
// defined as the path's starting short rate shortRates[0].
std::vector<double> realizedZeroRateCurve(const std::vector<double>& shortRates, double dt);

// One-factor Hull-White short rate model:
//   dr(t) = [theta(t) - a * r(t)] dt + sigma dW(t)
// theta(t) is fitted to the initial ForwardCurve so the model reprices it
// exactly in expectation:
//   theta(t) = df(0,t)/dt + a*f(0,t) + sigma^2/(2a) * (1 - exp(-2*a*t))
class HullWhite1F {
public:
    HullWhite1F(ForwardCurve curve, double a, double sigma);

    // Drift-fitting function theta(t).
    double theta(double t) const;

    struct SimulationResult {
        std::vector<std::vector<double>> paths;          // nPaths x (nSteps+1)
        std::vector<double> zeroRates;                    // nSteps+1, deterministic, shared across paths
        std::vector<std::vector<double>> zeroRateCurves;  // nPaths x (nSteps+1), realized per path
    };

    // Monte Carlo simulation of short rate paths via Euler-Maruyama.
    // Note: uses std::mt19937 + std::normal_distribution, so results are
    // reproducible run-to-run for a given seed but are NOT bit-identical
    // to Python's random.Random(seed).gauss stream.
    SimulationResult simulate(double T, int nSteps, int nPaths, std::optional<unsigned> seed = std::nullopt) const;

    // Runs simulate() and writes the resulting paths to a CSV file, one
    // row per time step: t, zero_rate, path_0, path_1, ..., path_{n-1}.
    void saveSimulatedPaths(const std::string& filename, double T, int nSteps, int nPaths,
                             std::optional<unsigned> seed = std::nullopt) const;

    double r0() const { return r0_; }
    double a() const { return a_; }
    double sigma() const { return sigma_; }
    const ForwardCurve& curve() const { return curve_; }

private:
    ForwardCurve curve_;
    double a_;
    double sigma_;
    double r0_;
};
