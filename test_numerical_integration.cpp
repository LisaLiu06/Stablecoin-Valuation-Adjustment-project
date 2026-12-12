// Regression tests for numerical_integration.{h,cpp}, mirroring the
// Python module's _test_all() function (split into named sub-tests here),
// plus a check of discount_factor.cpp's testSwapIntegrand() utility.

#include "numerical_integration.h"
#include "discount_factor.h"
#include "test_utils.h"

#include <cmath>
#include <iostream>
#include <vector>

using namespace std;

namespace {
constexpr double kPi = 3.14159265358979323846;
}

void testFactoriesAndOperators() {
    const double TOL = 1e-6;
    NumericalIntegrator ig(Integrand::constant(0.0));

    // --- factory: power ---
    ig.setIntegrand(Integrand::power(2)); // x^2, exact = 1/3
    checkNear(ig.gaussLegendre(1.0), 1.0 / 3.0, TOL, "power(2) mismatch");

    // --- factory: polynomial ---
    ig.setIntegrand(Integrand::polynomial({0, 0, 1})); // 0 + 0x + 1x^2 = x^2
    checkNear(ig.simpson(1.0, 1000), 1.0 / 3.0, TOL, "polynomial mismatch");

    // --- factory: exponential ---
    ig.setIntegrand(Integrand::exponential(1.0)); // e^x, exact = e-1
    checkNear(ig.gaussLegendre(1.0), std::exp(1.0) - 1.0, TOL, "exponential mismatch");

    // --- factory: constant ---
    ig.setIntegrand(Integrand::constant(3.0)); // 3, exact = 3*T
    checkNear(ig.simpson(2.0, 100), 6.0, TOL, "constant mismatch");

    // --- factory: piecewise ---
    // f(x) = 0 for x<1, 1 for x>=1 -> integral on [0,2] = 1
    Integrand pw = Integrand::piecewise({1.0}, { [](double) { return 0.0; }, [](double) { return 1.0; } });
    ig.setIntegrand(pw);
    // jump discontinuity -> O(h) error at breakpoint, so tolerance is relaxed
    checkNear(ig.trapezoidal(2.0, 10000), 1.0, 1e-3, "piecewise mismatch");

    // --- operator: scalar * f ---
    Integrand f1 = 2.0 * Integrand::power(1); // 2x, exact on [0,1] = 1
    ig.setIntegrand(f1);
    checkNear(ig.gaussLegendre(1.0), 1.0, TOL, "scalar*f mismatch");

    // --- operator: f + g ---
    Integrand f2 = Integrand::power(2) + Integrand::exponential(); // x^2 + e^x
    ig.setIntegrand(f2);
    checkNear(ig.gaussLegendre(1.0), 1.0 / 3.0 + (std::exp(1.0) - 1.0), TOL, "f+g mismatch");

    // --- operator: f * g ---
    Integrand f3 = Integrand::constant(2.0) * Integrand::power(2); // 2x^2, exact = 2/3
    ig.setIntegrand(f3);
    checkNear(ig.gaussLegendre(1.0), 2.0 / 3.0, TOL, "f*g mismatch");

    // --- plain callable still accepted ---
    ig.setIntegrand([](double x) { return std::sin(x); });
    checkNear(ig.gaussLegendre(kPi), 2.0, 1e-8, "plain callable mismatch");
}

void testCompositeIntegrand() {
    Date d1(2026, 1, 1), d2(2027, 1, 1), d3(2031, 1, 1), d4(2036, 1, 1);
    DiscountFactor curve(vector<Date>{d1, d2, d3, d4}, vector<double>{0.04, 0.045, 0.05, 0.055});
    double F = 100.0, K = 100.0, sigma = 0.20, T = 10.0, tau = 0.5, lam = 0.3;

    NumericalIntegrator ig(Integrand::constant(0.0));

    // ATM call == ATM put (same BS price) => integrals must be equal
    ig.setCompositeIntegrand(curve, F, K, sigma, T, tau, lam, "call");
    double callGl = ig.gaussLegendre(5.0);

    ig.setCompositeIntegrand(curve, F, K, sigma, T, tau, lam, "put");
    double putGl = ig.gaussLegendre(5.0);

    checkNear(callGl, putGl, 1e-8, "ATM call/put integrals must be equal");

    // Result must be positive (all three factors are positive for t > 0)
    checkTrue(callGl > 0, "composite integral must be positive");

    // Simpson convergence: halving the step count should reduce error by ~16x (O(h^4))
    ig.setCompositeIntegrand(curve, F, K, sigma, T, tau, lam, "call");
    double simp2k = ig.simpson(5.0, 2000);
    double simp10k = ig.simpson(5.0, 10000);
    checkTrue(std::fabs(simp2k - simp10k) / simp10k < 1e-5, "Simpson convergence check");

    // GL and Simpson should agree within GL's accuracy on this non-polynomial integrand
    checkTrue(std::fabs(simp10k - callGl) / simp10k < 1e-2, "GL vs Simpson sanity check");

    // --- invalid option string rejected ---
    bool threw = false;
    try { ig.setCompositeIntegrand(curve, F, K, sigma, T, tau, lam, "straddle"); }
    catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for invalid option string");
}

void testSwapNpvIntegrand() {
    Date swapStart(2026, 1, 1);
    DiscountFactor forecastCurve(vector<Date>{swapStart}, vector<double>{0.03});
    DiscountFactor discountCurve(vector<Date>{swapStart}, vector<double>{0.05});
    FixedLeg fixedLeg(swapStart, 0.04, 2.0, 2, 100.0);
    FloatLeg floatLeg(swapStart, 0.01, forecastCurve, 2.0, 2, 100.0);
    Swap recSwap(fixedLeg, floatLeg, "REC");

    double swapTau = 0.5, swapLam = 0.3;
    NumericalIntegrator ig(Integrand::constant(0.0));
    ig.setSwapNpvIntegrand(recSwap, discountCurve, swapTau, swapLam);
    double swapGl = ig.gaussLegendre(2.0);
    double swapSimp = ig.simpson(2.0, 2000);

    // Floored-NPV integrand is non-negative everywhere => integral >= 0
    checkTrue(swapGl >= 0.0, "swap NPV integral must be non-negative");

    // GL and Simpson should agree closely
    checkTrue(std::fabs(swapSimp - swapGl) / std::max(std::fabs(swapSimp), 1e-12) < 1e-2,
              "GL vs Simpson sanity check for swap NPV integrand");
}

void testSwapIntegrandUtility() {
    Date start(2026, 1, 1);
    vector<DiscountFactor> curves = {
        DiscountFactor(vector<Date>{start}, vector<double>{0.03}),
        DiscountFactor(vector<Date>{start}, vector<double>{0.04}),
        DiscountFactor(vector<Date>{start}, vector<double>{0.05}),
    };

    pair<double, vector<double>> result = testSwapIntegrand(start, 0.04, 0.0, 5.0, curves, 2, "REC");
    double avgVal = result.first;
    const vector<double>& vals = result.second;

    checkTrue(vals.size() == curves.size(), "expected one integrated value per curve");
    for (double v : vals) checkTrue(v >= 0.0, "swap NPV integrand should be non-negative");

    double sum = 0.0;
    for (double v : vals) sum += v;
    checkNear(avgVal, sum / curves.size(), 1e-12, "average mismatch");
}

int main() {
    int failures = 0;
    failures += !runTest("testFactoriesAndOperators", testFactoriesAndOperators);
    failures += !runTest("testCompositeIntegrand", testCompositeIntegrand);
    failures += !runTest("testSwapNpvIntegrand", testSwapNpvIntegrand);
    failures += !runTest("testSwapIntegrandUtility", testSwapIntegrandUtility);

    cout << "\n";
    if (failures == 0) cout << "All numerical_integration tests passed.\n";
    else cout << failures << " numerical_integration test(s) failed.\n";
    return failures == 0 ? 0 : 1;
}
