#pragma once

#include <vector>
#include <string>
#include <utility>

#include "date_utils.h"

// ----------------------------------------------------------------------
// Black-Scholes pricing
// ----------------------------------------------------------------------

// Standard normal CDF via Horner's method (Abramowitz & Stegun 26.2.17).
double normCdf(double x);

struct BSPrice {
    double call;
    double put;
};

// European option price under Black-Scholes using the forward F.
// tau = T - t is the time to expiry; if tau <= 0 the intrinsic value is
// returned undiscounted. Throws std::invalid_argument if sigma <= 0 while
// tau > 0.
BSPrice blackScholes(double F, double K, double r, double sigma, double T, double t = 0.0);

// ----------------------------------------------------------------------
// Hazard / decay function
// ----------------------------------------------------------------------

// lam * exp(-lam * t): exponential PDF / hazard intensity function.
// Throws std::invalid_argument if lam <= 0 or t < 0.
double exponentialDecay(double t, double lam);

// ----------------------------------------------------------------------
// DiscountFactor: zero rate curve (dates + continuously-compounded zero
// rates), discount factors via linear interpolation, ACT/365 day count.
// ----------------------------------------------------------------------

class DiscountFactor {
public:
    DiscountFactor(std::vector<Date> dates, std::vector<double> zeroRates);

    // Builds a curve from ACT/365 year fractions (years from originDate)
    // and spot rates, instead of explicit calendar dates.
    static DiscountFactor fromYearFractions(const std::vector<double>& yearFractions,
                                             const std::vector<double>& spotRates,
                                             const Date& originDate);

    Date originDate() const { return dates_.front(); }

    double zeroRate(const Date& targetDate) const;

    // Interpolated zero rate for t years from the first curve date.
    // Flat extrapolation beyond curve ends.
    double zeroRateFromYears(double t) const;

    // Intended to be DF(t) - DF(t+tau); as implemented (matching the
    // original Python), it actually computes
    //   DF(t) * (1 - exp(-zero_rate(t) * tau))
    // i.e. it reuses the zero rate at t (not at t+tau) for the second
    // leg. This is close to DF(t)-DF(t+tau) for small tau or a flat
    // curve, but is not exact on a sloped curve. Kept as-is for fidelity
    // to the source.
    double discountFactorDifference(double t, double tau) const;

    // Thin wrapper around exponentialDecay.
    double hazardRate(double t, double lam) const;

    // Discount factor from valuationDate to targetDate.
    double discountFactor(const Date& valuationDate, const Date& targetDate) const;

private:
    std::vector<Date> dates_;
    std::vector<double> rates_;

    std::vector<double> yearFractions() const;
    double interpolateRate(const Date& targetDate) const;
};

// Reads a list of zero rate curves from a CSV file, one curve per path
// column. File format: header "t,zero_rate,path_0,path_1,...,path_{n-1}",
// each row a year fraction from curveStartDate and one value per path.
// Each path column becomes its own DiscountFactor curve, floored at 0
// (simulated rates can go negative; the floor keeps the curve usable).
std::vector<DiscountFactor> readCurvesFromFile(const std::string& filename, const Date& curveStartDate);

// ----------------------------------------------------------------------
// ForwardCurve: instantaneous forward rate curve, piecewise-linear
// between pillars, flat-extrapolated beyond either end.
// ----------------------------------------------------------------------

class ForwardCurve {
public:
    ForwardCurve(std::vector<double> yearFractions, std::vector<double> forwardRates, Date curveStartDate);

    // Back out the piecewise-linear forward rates that exactly reproduce
    // the given spot zero rates at each pillar.
    static ForwardCurve fromZeroRates(const std::vector<double>& yearFractions,
                                       const std::vector<double>& zeroRates,
                                       const Date& curveStartDate);

    double forwardRate(double t) const;

    // DF(t) = exp(-integral_0^t f(s) ds), integrated exactly via the
    // trapezoidal rule over each linear forward segment.
    double calcDF(double t) const;

    // Spot (continuously-compounded) zero rate at each given year
    // fraction: R(t) = -ln(DF(t))/t, with R(0) := forwardRate(0).
    std::vector<double> spotZeroRates(const std::vector<double>& yearFractions) const;

    Date curveStartDate() const { return curveStartDate_; }

private:
    std::vector<double> yearFractions_;
    std::vector<double> forwardRates_;
    Date curveStartDate_;
    std::vector<double> cumIntegral_;
};

// ----------------------------------------------------------------------
// Swap legs
// ----------------------------------------------------------------------

// Fixed leg of a swap: a stream of fixed-rate cashflows paid periodically
// from startDate out to maturity (T years from startDate).
class FixedLeg {
public:
    FixedLeg(Date startDate, double fixedRate, double T, int paymentFrequency, double notional = 1.0);

    // ACT/365 payment dates, spaced 1/paymentFrequency years apart.
    std::vector<Date> paymentDates() const;

    // Discounts each fixed-rate cashflow back to valuationDate and sums.
    // Cashflows on or before valuationDate are excluded.
    double npv(const Date& valuationDate, const DiscountFactor& discountCurve) const;

private:
    Date startDate_;
    double fixedRate_;
    double T_;
    int paymentFrequency_;
    double notional_;
};

// Floating leg of a swap: each cashflow is sized off a spot rate read
// from a forecast curve at the payment date, plus a fixed spread.
class FloatLeg {
public:
    FloatLeg(Date startDate, double spread, DiscountFactor forecastCurve, double T,
             int paymentFrequency, double notional = 1.0);

    std::vector<Date> paymentDates() const;

    // Interpolated zero rate off the forecast curve at paymentDate.
    double spotRate(const Date& paymentDate) const;

    // Floating rate for the period ending on paymentDate: spot + spread.
    double floatRate(const Date& paymentDate) const;

    double npv(const Date& valuationDate, const DiscountFactor& discountCurve) const;

private:
    Date startDate_;
    double spread_;
    DiscountFactor forecastCurve_;
    double T_;
    int paymentFrequency_;
    double notional_;
};

// Vanilla interest-rate swap: fixed leg + float leg, valued from the
// perspective of either the fixed-rate payer ("PAY") or receiver ("REC").
class Swap {
public:
    Swap(FixedLeg fixedLeg, FloatLeg floatLeg, std::string payOrRec);

    // PAY (pays fixed, receives float): float leg NPV - fixed leg NPV
    // REC (receives fixed, pays float): fixed leg NPV - float leg NPV
    double npv(const Date& valuationDate, const DiscountFactor& discountCurve) const;

private:
    FixedLeg fixedLeg_;
    FloatLeg floatLeg_;
    std::string payOrRec_;
};

// Builds one fixed leg and, per curve in `curves`, a float leg + pay/rec
// swap (that curve serving as both forecast and discount curve for its
// scenario); values the swap-NPV composite integrand once per curve via
// NumericalIntegrator::setSwapNpvIntegrand + Simpson's rule, and averages
// across all of them. Returns (averageValue, perCurveValues).
std::pair<double, std::vector<double>> testSwapIntegrand(
    const Date& startDate, double fixedRate, double spread, double T,
    const std::vector<DiscountFactor>& curves, int payFrequency = 2, const std::string& payOrRec = "PAY");
