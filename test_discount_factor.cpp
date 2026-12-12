// Regression tests for discount_factor.{h,cpp}, mirroring the Python
// module's test_black_scholes / test_forward_curve / test_fixed_leg /
// test_float_leg / test_swap functions.
//
// (test_read_curves_from_file lives in test_hull_white.cpp instead, since
// it needs HullWhite1F to generate its fixture data -- same reasoning as
// the Python original's lazy `from hull_white import HullWhite1F` inside
// that test, done here via one-directional header dependency instead.)

#include "discount_factor.h"
#include "test_utils.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace std;

void testBlackScholes() {
    const double TOL = 1e-4;

    // --- ATM call/put parity: call - put == DF * (F - K) ---
    BSPrice price = blackScholes(100, 100, 0.05, 0.20, 1.0);
    double parity = std::exp(-0.05 * 1.0) * (100 - 100);
    checkNear(price.call - price.put, parity, TOL, "put-call parity failed");

    // --- Known reference value: F=110, K=100, r=0.05, sigma=0.25, T=0.5 ---
    price = blackScholes(110, 100, 0.05, 0.25, 0.5);
    checkNear(price.call, 13.109, 0.01, "call price off");

    // --- Deep ITM call approaches DF*(F-K) ---
    price = blackScholes(200, 100, 0.05, 0.20, 1.0);
    double lowerBound = std::exp(-0.05) * (200 - 100);
    checkTrue(price.call > lowerBound * 0.99, "deep ITM call below intrinsic");

    // --- Zero expiry returns intrinsic ---
    price = blackScholes(105, 100, 0.05, 0.20, 0.0);
    checkTrue(price.call == 5.0 && price.put == 0.0, "zero-expiry intrinsic failed");

    // --- sigma <= 0 with positive tau is rejected ---
    bool threw = false;
    try { blackScholes(100, 100, 0.05, 0.0, 1.0); }
    catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for non-positive sigma");
}

void testForwardCurve() {
    const double TOL = 1e-9;
    Date start(2026, 1, 1);

    // --- Flat forward curve: DF(t) == exp(-r*t) exactly ---
    double flatRate = 0.04;
    ForwardCurve flat(vector<double>{0.0, 10.0}, vector<double>{flatRate, flatRate}, start);
    for (double t : {0.0, 0.25, 1.0, 3.7, 10.0, 20.0}) {
        checkNear(flat.calcDF(t), std::exp(-flatRate * t), TOL, "flat DF mismatch at t=" + to_string(t));
        checkNear(flat.forwardRate(t), flatRate, TOL, "flat forward rate mismatch at t=" + to_string(t));
    }

    // --- calcDF(0) == 1.0 regardless of curve shape ---
    ForwardCurve sloped(vector<double>{0.0, 1.0, 2.0, 5.0}, vector<double>{0.03, 0.035, 0.04, 0.05}, start);
    checkTrue(sloped.calcDF(0.0) == 1.0, "DF(0) should be exactly 1.0");

    // --- forward_rate interpolates linearly between pillars ---
    checkNear(sloped.forwardRate(0.5), 0.0325, TOL, "midpoint forward rate mismatch");

    // --- forward_rate flat-extrapolates beyond the last pillar ---
    checkNear(sloped.forwardRate(10.0), 0.05, TOL, "extrapolated forward rate mismatch");

    // --- calcDF matches brute-force numerical integration (fine trapezoidal grid) ---
    auto bruteForceDF = [](const ForwardCurve& curve, double t, int n = 200000) {
        double h = t / n;
        double total = 0.5 * (curve.forwardRate(0.0) + curve.forwardRate(t));
        for (int i = 1; i < n; ++i) total += curve.forwardRate(i * h);
        return std::exp(-total * h);
    };
    for (double t : {0.5, 1.0, 2.0, 3.5, 5.0, 8.0}) {
        double exact = sloped.calcDF(t);
        double brute = bruteForceDF(sloped, t);
        checkNear(exact, brute, 1e-6, "calcDF vs brute force mismatch at t=" + to_string(t));
    }

    // --- DF is monotonically decreasing for a positive-rate curve ---
    vector<double> dfs;
    for (double t : {0.0, 1.0, 2.0, 5.0, 8.0}) dfs.push_back(sloped.calcDF(t));
    for (size_t i = 0; i + 1 < dfs.size(); ++i)
        checkTrue(dfs[i] > dfs[i + 1], "DF should be strictly decreasing");

    // --- spot_zero_rates: flat curve returns the flat rate everywhere, including t=0 ---
    vector<double> flatZr = flat.spotZeroRates({0.0, 0.25, 1.0, 3.7, 10.0});
    for (double r : flatZr) checkNear(r, flatRate, TOL, "flat spot zero rates mismatch");

    // --- spot_zero_rates: matches -ln(DF(t))/t for a sloped curve ---
    vector<double> queryDates = {0.0, 0.5, 1.0, 2.0, 5.0, 8.0};
    vector<double> slopedZr = sloped.spotZeroRates(queryDates);
    checkTrue(slopedZr[0] == sloped.forwardRate(0.0), "R(0) should equal the curve's forward rate at t=0");
    for (size_t i = 1; i < queryDates.size(); ++i) {
        double expectedR = -std::log(sloped.calcDF(queryDates[i])) / queryDates[i];
        checkNear(slopedZr[i], expectedR, TOL, "spot zero rate mismatch at t=" + to_string(queryDates[i]));
    }

    // --- Invalid construction rejected ---
    bool threw = false;
    try { ForwardCurve bad(vector<double>{0.0, 1.0}, vector<double>{0.03}, start); }
    catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for mismatched lengths");

    threw = false;
    try { ForwardCurve bad(vector<double>{}, vector<double>{}, start); }
    catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for empty curve");

    // --- from_zero_rates: flat curve round-trips to the same flat forward rate ---
    ForwardCurve flatFromZr = ForwardCurve::fromZeroRates({0.0, 1.0, 5.0, 10.0},
                                                           {flatRate, flatRate, flatRate, flatRate}, start);
    for (double t : {0.0, 0.5, 1.0, 3.7, 5.0, 10.0, 20.0})
        checkNear(flatFromZr.forwardRate(t), flatRate, TOL, "flat round-trip mismatch at t=" + to_string(t));

    // --- from_zero_rates: round-trips a sloped curve's own spot zero rates ---
    vector<double> slopedPillars = {0.0, 1.0, 2.0, 5.0};
    vector<double> slopedZeroRates = sloped.spotZeroRates(slopedPillars);
    ForwardCurve reconstructed = ForwardCurve::fromZeroRates(slopedPillars, slopedZeroRates, start);
    for (size_t i = 0; i < slopedPillars.size(); ++i)
        checkNear(reconstructed.forwardRate(slopedPillars[i]), sloped.forwardRate(slopedPillars[i]), TOL,
                  "reconstructed forward rate mismatch at pillar t=" + to_string(slopedPillars[i]));
    for (double t : {0.0, 0.5, 1.0, 1.5, 2.0, 3.5, 5.0})
        checkNear(reconstructed.calcDF(t), sloped.calcDF(t), TOL, "reconstructed DF mismatch at t=" + to_string(t));
    for (size_t i = 0; i < slopedPillars.size(); ++i)
        checkNear(reconstructed.spotZeroRates({slopedPillars[i]})[0], slopedZeroRates[i], TOL,
                  "reconstructed zero rate mismatch at t=" + to_string(slopedPillars[i]));

    // --- from_zero_rates: first pillar at t > 0 (no explicit t=0 point) ---
    ForwardCurve noZeroPillar = ForwardCurve::fromZeroRates({1.0, 2.0, 5.0}, {0.03, 0.035, 0.04}, start);
    checkNear(noZeroPillar.forwardRate(1.0), 0.03, TOL, "first-pillar forward rate should equal its own zero rate");
    vector<double> pillars2 = {1.0, 2.0, 5.0}, rates2 = {0.03, 0.035, 0.04};
    for (size_t i = 0; i < pillars2.size(); ++i)
        checkNear(noZeroPillar.spotZeroRates({pillars2[i]})[0], rates2[i], TOL,
                  "no-zero-pillar round-trip mismatch at t=" + to_string(pillars2[i]));
}

void testFixedLeg() {
    const double TOL = 1e-8;
    Date start(2026, 1, 1);
    double r = 0.05;

    // Flat curve: a single pillar gives the same zero rate everywhere
    DiscountFactor flatCurve(vector<Date>{start}, vector<double>{r});

    // --- 2y leg, semi-annual, notional 100: NPV at start == sum of DF'd cashflows ---
    FixedLeg leg(start, 0.04, 2.0, 2, 100.0);
    double cashflow = 100.0 * 0.04 / 2;
    vector<Date> dates = leg.paymentDates();
    double expected = 0.0;
    for (const auto& d : dates) expected += cashflow * std::exp(-r * static_cast<double>(d - start) / 365.0);
    double npv = leg.npv(start, flatCurve);
    checkNear(npv, expected, TOL, "NPV mismatch");

    // --- Four payment dates, spaced 6 months apart ---
    checkTrue(dates.size() == 4, "expected 4 payments, got " + to_string(dates.size()));
    checkTrue(dates.back() == start.addDays(730), "final payment date off");

    // --- Valuing after the first payment excludes it from NPV ---
    double npvAfterFirst = leg.npv(dates[0], flatCurve);
    double expectedAfterFirst = 0.0;
    for (size_t i = 1; i < dates.size(); ++i)
        expectedAfterFirst += cashflow * std::exp(-r * static_cast<double>(dates[i] - dates[0]) / 365.0);
    checkNear(npvAfterFirst, expectedAfterFirst, TOL, "post-payment NPV mismatch");

    // --- Valuing at/after the final payment gives zero NPV ---
    checkTrue(leg.npv(dates.back(), flatCurve) == 0.0, "NPV should be zero at maturity");

    // --- Invalid construction rejected ---
    bool threw = false;
    try { FixedLeg bad(start, 0.04, 0.0, 2, 100.0); }
    catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for non-positive T");
}

void testFloatLeg() {
    const double TOL = 1e-8;
    Date start(2026, 1, 1);
    double forecastRate = 0.03, discountRate = 0.05, spread = 0.01;

    // Flat curves: a single pillar gives the same zero rate everywhere
    DiscountFactor forecastCurve(vector<Date>{start}, vector<double>{forecastRate});
    DiscountFactor discountCurve(vector<Date>{start}, vector<double>{discountRate});

    // --- 2y leg, semi-annual, notional 100: NPV at start == sum of DF'd cashflows ---
    FloatLeg leg(start, spread, forecastCurve, 2.0, 2, 100.0);
    vector<Date> dates = leg.paymentDates();
    double floatRate = forecastRate + spread; // flat forecast curve -> same rate every period
    double cashflow = 100.0 * floatRate / 2;
    double expected = 0.0;
    for (const auto& d : dates)
        expected += cashflow * std::exp(-discountRate * static_cast<double>(d - start) / 365.0);
    double npv = leg.npv(start, discountCurve);
    checkNear(npv, expected, TOL, "NPV mismatch");

    // --- Four payment dates, spaced 6 months apart ---
    checkTrue(dates.size() == 4, "expected 4 payments, got " + to_string(dates.size()));
    checkTrue(dates.back() == start.addDays(730), "final payment date off");

    // --- Forecast and discount curves are independent ---
    double sameCurveNpv = leg.npv(start, forecastCurve);
    checkTrue(std::fabs(sameCurveNpv - npv) > TOL, "NPV should differ when discounting off forecast curve");

    // --- Valuing after the first payment excludes it from NPV ---
    double npvAfterFirst = leg.npv(dates[0], discountCurve);
    double expectedAfterFirst = 0.0;
    for (size_t i = 1; i < dates.size(); ++i)
        expectedAfterFirst += cashflow * std::exp(-discountRate * static_cast<double>(dates[i] - dates[0]) / 365.0);
    checkNear(npvAfterFirst, expectedAfterFirst, TOL, "post-payment NPV mismatch");

    // --- Valuing at/after the final payment gives zero NPV ---
    checkTrue(leg.npv(dates.back(), discountCurve) == 0.0, "NPV should be zero at maturity");
}

void testSwap() {
    const double TOL = 1e-8;
    Date start(2026, 1, 1);
    DiscountFactor forecastCurve(vector<Date>{start}, vector<double>{0.03});
    DiscountFactor discountCurve(vector<Date>{start}, vector<double>{0.05});

    FixedLeg fixedLeg(start, 0.04, 2.0, 2, 100.0);
    FloatLeg floatLeg(start, 0.01, forecastCurve, 2.0, 2, 100.0);

    double fixedNpv = fixedLeg.npv(start, discountCurve);
    double floatNpv = floatLeg.npv(start, discountCurve);

    // --- PAY: float - fixed ---
    Swap paySwap(fixedLeg, floatLeg, "PAY");
    checkNear(paySwap.npv(start, discountCurve), floatNpv - fixedNpv, TOL, "PAY swap NPV mismatch");

    // --- REC: fixed - float ---
    Swap recSwap(fixedLeg, floatLeg, "REC");
    checkNear(recSwap.npv(start, discountCurve), fixedNpv - floatNpv, TOL, "REC swap NPV mismatch");

    // --- PAY and REC on the same legs are mirror images ---
    checkNear(paySwap.npv(start, discountCurve) + recSwap.npv(start, discountCurve), 0.0, TOL,
              "PAY/REC NPVs should cancel out");

    // --- Invalid flag rejected ---
    bool threw = false;
    try { Swap bad(fixedLeg, floatLeg, "SELL"); }
    catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for invalid pay_or_rec");
}

int main() {
    int failures = 0;
    failures += !runTest("testBlackScholes", testBlackScholes);
    failures += !runTest("testForwardCurve", testForwardCurve);
    failures += !runTest("testFixedLeg", testFixedLeg);
    failures += !runTest("testFloatLeg", testFloatLeg);
    failures += !runTest("testSwap", testSwap);

    cout << "\n";
    if (failures == 0) cout << "All discount_factor tests passed.\n";
    else cout << failures << " discount_factor test(s) failed.\n";
    return failures == 0 ? 0 : 1;
}
