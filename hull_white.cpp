#include "hull_white.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <random>
#include <stdexcept>

double instantaneousForward(const ForwardCurve& curve, double t) {
    return curve.forwardRate(t);
}

namespace {

// df(0, t)/dt, estimated by central finite difference of the forward rate.
double forwardSlope(const ForwardCurve& curve, double t, double bump = 1e-4) {
    double tLo = std::max(t - bump, 0.0);
    double tHi = t + bump;
    return (curve.forwardRate(tHi) - curve.forwardRate(tLo)) / (tHi - tLo);
}

} // namespace

std::vector<double> realizedZeroRateCurve(const std::vector<double>& shortRates, double dt) {
    std::vector<double> zr;
    zr.reserve(shortRates.size());
    zr.push_back(shortRates[0]);
    double cum = 0.0;
    for (size_t k = 1; k < shortRates.size(); ++k) {
        cum += 0.5 * (shortRates[k - 1] + shortRates[k]) * dt;
        zr.push_back(cum / (static_cast<double>(k) * dt));
    }
    return zr;
}

HullWhite1F::HullWhite1F(ForwardCurve curve, double a, double sigma)
    : curve_(std::move(curve)), a_(a), sigma_(sigma) {
    if (a <= 0.0) throw std::invalid_argument("a (mean reversion speed) must be positive");
    if (sigma <= 0.0) throw std::invalid_argument("sigma (volatility) must be positive");
    r0_ = instantaneousForward(curve_, 0.0);
}

double HullWhite1F::theta(double t) const {
    double f = instantaneousForward(curve_, t);
    double dfDt = forwardSlope(curve_, t);
    return dfDt + a_ * f + (sigma_ * sigma_ / (2.0 * a_)) * (1.0 - std::exp(-2.0 * a_ * t));
}

HullWhite1F::SimulationResult HullWhite1F::simulate(double T, int nSteps, int nPaths,
                                                     std::optional<unsigned> seed) const {
    if (T <= 0.0) throw std::invalid_argument("T must be positive");
    if (nSteps <= 0) throw std::invalid_argument("n_steps must be positive");
    if (nPaths <= 0) throw std::invalid_argument("n_paths must be positive");

    std::mt19937 rng(seed.has_value() ? seed.value() : std::random_device{}());
    std::normal_distribution<double> normal(0.0, 1.0);

    double dt = T / nSteps;
    double sqrtDt = std::sqrt(dt);

    SimulationResult result;
    result.paths.reserve(static_cast<size_t>(nPaths));
    for (int p = 0; p < nPaths; ++p) {
        double r = r0_;
        std::vector<double> path;
        path.reserve(static_cast<size_t>(nSteps) + 1);
        path.push_back(r);
        for (int i = 0; i < nSteps; ++i) {
            double t = i * dt;
            double dr = (theta(t) - a_ * r) * dt + sigma_ * sqrtDt * normal(rng);
            r += dr;
            path.push_back(r);
        }
        result.paths.push_back(std::move(path));
    }

    std::vector<double> timePoints;
    timePoints.reserve(static_cast<size_t>(nSteps) + 1);
    for (int i = 0; i <= nSteps; ++i) timePoints.push_back(i * dt);
    result.zeroRates = curve_.spotZeroRates(timePoints);

    result.zeroRateCurves.reserve(result.paths.size());
    for (const auto& path : result.paths)
        result.zeroRateCurves.push_back(realizedZeroRateCurve(path, dt));

    return result;
}

void HullWhite1F::saveSimulatedPaths(const std::string& filename, double T, int nSteps, int nPaths,
                                      std::optional<unsigned> seed) const {
    SimulationResult result = simulate(T, nSteps, nPaths, seed);
    double dt = T / nSteps;

    std::ofstream f(filename);
    if (!f) throw std::runtime_error("could not open file for writing: " + filename);

    f << "t,zero_rate";
    for (int i = 0; i < nPaths; ++i) f << ",path_" << i;
    f << "\n";

    f << std::setprecision(17);
    for (int k = 0; k <= nSteps; ++k) {
        double t = k * dt;
        f << t << "," << result.zeroRates[static_cast<size_t>(k)];
        for (int i = 0; i < nPaths; ++i) f << "," << result.paths[static_cast<size_t>(i)][static_cast<size_t>(k)];
        f << "\n";
    }
}
