#include "numerical_integration.h"

#include <cmath>
#include <stdexcept>

// Full definitions of DiscountFactor/Swap/blackScholes/exponentialDecay/
// FixedLeg/FloatLeg needed by the composite integrand builders below.
// numerical_integration.h itself only forward-declares DiscountFactor and
// Swap, so this is a one-directional dependency (this .cpp on
// discount_factor.h), not a circular one.
#include "discount_factor.h"

NumericalIntegrator::NumericalIntegrator(Integrand f) : f_(std::move(f)) {}
NumericalIntegrator::NumericalIntegrator(Integrand::Func f) : f_(Integrand(std::move(f))) {}

void NumericalIntegrator::setIntegrand(Integrand f) { f_ = std::move(f); }
void NumericalIntegrator::setIntegrand(Integrand::Func f) { f_ = Integrand(std::move(f)); }

void NumericalIntegrator::setCompositeIntegrand(const DiscountFactor& dfCurve, double F, double K, double sigma,
                                                 double T, double tau, double lam, const std::string& option) {
    if (option != "call" && option != "put")
        throw std::invalid_argument("option must be 'call' or 'put'");

    bool isCall = (option == "call");
    f_ = Integrand([dfCurve, F, K, sigma, T, tau, lam, isCall](double t) {
        double r = dfCurve.zeroRateFromYears(t);
        BSPrice bs = blackScholes(F, K, r, sigma, T, t);
        double price = isCall ? bs.call : bs.put;
        double dfd = dfCurve.discountFactorDifference(t, tau);
        double ed = exponentialDecay(t, lam);
        return price * dfd * ed;
    });
}

void NumericalIntegrator::setSwapNpvIntegrand(const Swap& swap, const DiscountFactor& discountCurve,
                                               double tau, double lam) {
    f_ = Integrand([swap, discountCurve, tau, lam](double t) {
        Date valuationDate = discountCurve.originDate().addDays(std::lround(t * 365.0));
        double npv = std::max(swap.npv(valuationDate, discountCurve), 0.0);
        double dfd = discountCurve.discountFactorDifference(t, tau);
        double ed = exponentialDecay(t, lam);
        return npv * dfd * ed;
    });
}

double NumericalIntegrator::trapezoidal(double T, int n) const {
    validate(T, n);
    double h = T / n;
    double total = 0.5 * (f_(0.0) + f_(T));
    for (int i = 1; i < n; ++i) total += f_(i * h);
    return total * h;
}

double NumericalIntegrator::simpson(double T, int n) const {
    validate(T, n);
    if (n % 2 != 0) throw std::invalid_argument("n must be even for Simpson's rule");
    double h = T / n;
    double total = f_(0.0) + f_(T);
    for (int i = 1; i < n; ++i) total += (i % 2 != 0 ? 4.0 : 2.0) * f_(i * h);
    return total * h / 3.0;
}

namespace {

const std::map<int, std::pair<std::vector<double>, std::vector<double>>>& glTables() {
    static const std::map<int, std::pair<std::vector<double>, std::vector<double>>> tables = {
        { 5, { { 0.0, -0.5384693101056831,  0.5384693101056831,
                     -0.9061798459386640,  0.9061798459386640 },
               { 0.5688888888888889,  0.4786286704993665,  0.4786286704993665,
                 0.2369268850561891,  0.2369268850561891 } } },
        { 10, { { -0.9739065285171717,  0.9739065285171717,
                  -0.8650633666889845,  0.8650633666889845,
                  -0.6794095682990244,  0.6794095682990244,
                  -0.4333953941292472,  0.4333953941292472,
                  -0.1488743389816312,  0.1488743389816312 },
                { 0.0666713443086881,  0.0666713443086881,
                  0.1494513491505806,  0.1494513491505806,
                  0.2190863625159820,  0.2190863625159820,
                  0.2692667193099963,  0.2692667193099963,
                  0.2955242247147529,  0.2955242247147529 } } },
    };
    return tables;
}

} // namespace

double NumericalIntegrator::gaussLegendre(double T, int nPoints) const {
    if (T < 0.0) throw std::invalid_argument("T must be >= 0");
    const auto& tables = glTables();
    auto it = tables.find(nPoints);
    if (it == tables.end()) throw std::invalid_argument("n_points must be one of {5, 10}");
    const std::vector<double>& nodes = it->second.first;
    const std::vector<double>& weights = it->second.second;
    double half = T / 2.0;
    double mid = half;
    double total = 0.0;
    for (size_t i = 0; i < nodes.size(); ++i) total += weights[i] * f_(mid + half * nodes[i]);
    return half * total;
}

void NumericalIntegrator::validate(double T, int n) {
    if (T < 0.0) throw std::invalid_argument("T must be >= 0");
    if (n < 1) throw std::invalid_argument("n must be >= 1");
}
