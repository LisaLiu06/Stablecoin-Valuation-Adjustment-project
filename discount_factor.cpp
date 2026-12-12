#include "discount_factor.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

// numerical_integration.h only forward-declares DiscountFactor/Swap, so
// including it here (after discount_factor.h has fully defined them) does
// not create a circular *header* dependency -- mirrors the Python
// original's lazy `from numerical_integration import NumericalIntegrator`
// inside test_swap_integrand.
#include "numerical_integration.h"

// ----------------------------------------------------------------------
// Black-Scholes pricing
// ----------------------------------------------------------------------

namespace {
constexpr double kPi = 3.14159265358979323846;
}

double normCdf(double x) {
    if (x < 0.0) return 1.0 - normCdf(-x);
    double k = 1.0 / (1.0 + 0.2316419 * x);
    double poly = k * (0.319381530
                + k * (-0.356563782
                + k * (1.781477937
                + k * (-1.821255978
                + k *  1.330274429))));
    return 1.0 - (1.0 / std::sqrt(2 * kPi)) * std::exp(-0.5 * x * x) * poly;
}

BSPrice blackScholes(double F, double K, double r, double sigma, double T, double t) {
    double tau = T - t;
    if (tau <= 0.0) {
        return BSPrice{ std::max(F - K, 0.0), std::max(K - F, 0.0) };
    }
    if (sigma <= 0.0) {
        throw std::invalid_argument("sigma must be positive");
    }

    double d1 = (std::log(F / K) + 0.5 * sigma * sigma * tau) / (sigma * std::sqrt(tau));
    double d2 = d1 - sigma * std::sqrt(tau);

    double df = std::exp(-r * tau);
    double call = df * (F * normCdf(d1) - K * normCdf(d2));
    double put  = df * (K * normCdf(-d2) - F * normCdf(-d1));

    call = std::max(call, 0.0);
    put  = std::max(put, 0.0);

    return BSPrice{ call, put };
}

// ----------------------------------------------------------------------
// Hazard / decay function
// ----------------------------------------------------------------------

double exponentialDecay(double t, double lam) {
    if (lam <= 0.0) throw std::invalid_argument("lam must be positive");
    if (t < 0.0) throw std::invalid_argument("t must be >= 0");
    return lam * std::exp(-lam * t);
}

// ----------------------------------------------------------------------
// DiscountFactor
// ----------------------------------------------------------------------

DiscountFactor::DiscountFactor(std::vector<Date> dates, std::vector<double> zeroRates) {
    if (dates.size() != zeroRates.size())
        throw std::invalid_argument("dates and zero_rates must have the same length");
    if (dates.empty())
        throw std::invalid_argument("at least one date/rate pair is required");

    std::vector<size_t> idx(dates.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return dates[a] < dates[b]; });

    dates_.reserve(dates.size());
    rates_.reserve(dates.size());
    for (size_t i : idx) {
        dates_.push_back(dates[i]);
        rates_.push_back(zeroRates[i]);
    }
}

DiscountFactor DiscountFactor::fromYearFractions(const std::vector<double>& yearFractions,
                                                  const std::vector<double>& spotRates,
                                                  const Date& originDate) {
    std::vector<Date> dates;
    dates.reserve(yearFractions.size());
    for (double t : yearFractions) {
        dates.push_back(originDate.addDays(std::lround(t * 365.0)));
    }
    return DiscountFactor(dates, spotRates);
}

double DiscountFactor::zeroRate(const Date& targetDate) const {
    return interpolateRate(targetDate);
}

double DiscountFactor::zeroRateFromYears(double t) const {
    if (t < 0.0) throw std::invalid_argument("t must be >= 0");
    std::vector<double> yearFracs = yearFractions();

    if (t <= yearFracs.front()) return rates_.front();
    if (t >= yearFracs.back()) return rates_.back();

    auto it = std::upper_bound(yearFracs.begin(), yearFracs.end(), t);
    size_t i = static_cast<size_t>(std::distance(yearFracs.begin(), it)) - 1;
    double alpha = (t - yearFracs[i]) / (yearFracs[i + 1] - yearFracs[i]);
    return rates_[i] + alpha * (rates_[i + 1] - rates_[i]);
}

double DiscountFactor::discountFactorDifference(double t, double tau) const {
    if (t < 0.0) throw std::invalid_argument("t must be >= 0");
    if (tau <= 0.0) throw std::invalid_argument("tau must be positive");

    double zeroRateT = zeroRateFromYears(t);
    double dfT   = std::exp(-zeroRateFromYears(t) * t);
    double dfTau = std::exp(-zeroRateFromYears(t) * tau);
    double dfDiff = dfT * (1.0 - dfTau);

    if (dfDiff < 0.0) {
        std::cerr << "Warning: discount factor difference negative: t=" << t
                  << ", tau=" << tau << ", df_t=" << dfT << ", df_tau=" << dfTau
                  << ", df_diff=" << dfDiff << ", zero_rate_t=" << zeroRateT << "\n";
    }
    assert(dfDiff >= 0.0 && "discount factor difference should be non-negative");
    return dfDiff;
}

double DiscountFactor::hazardRate(double t, double lam) const {
    return exponentialDecay(t, lam);
}

double DiscountFactor::discountFactor(const Date& valuationDate, const Date& targetDate) const {
    if (valuationDate < originDate() || targetDate < originDate())
        throw std::invalid_argument("valuation_date and target_date must be >= origin_date");
    if (targetDate < valuationDate)
        throw std::invalid_argument("target_date must be >= valuation_date");
    if (targetDate == valuationDate)
        return 1.0;

    double T = static_cast<double>(targetDate - originDate()) / 365.0;
    double r = interpolateRate(targetDate);

    double T2 = static_cast<double>(valuationDate - originDate()) / 365.0;
    double r2 = interpolateRate(valuationDate);

    return std::exp(-r * T) / std::exp(-r2 * T2);
}

std::vector<double> DiscountFactor::yearFractions() const {
    long origin = dates_.front().toOrdinal();
    std::vector<double> out;
    out.reserve(dates_.size());
    for (const auto& d : dates_) out.push_back(static_cast<double>(d.toOrdinal() - origin) / 365.0);
    return out;
}

double DiscountFactor::interpolateRate(const Date& targetDate) const {
    if (targetDate <= dates_.front()) return rates_.front();
    if (targetDate >= dates_.back()) return rates_.back();

    for (size_t i = 0; i + 1 < dates_.size(); ++i) {
        if (dates_[i] <= targetDate && targetDate <= dates_[i + 1]) {
            long t0 = dates_[i].toOrdinal();
            long t1 = dates_[i + 1].toOrdinal();
            long t  = targetDate.toOrdinal();
            double alpha = static_cast<double>(t - t0) / static_cast<double>(t1 - t0);
            return rates_[i] + alpha * (rates_[i + 1] - rates_[i]);
        }
    }
    return rates_.back(); // unreachable, mirrors the Python fallback
}

// ----------------------------------------------------------------------
// CSV helpers / readCurvesFromFile
// ----------------------------------------------------------------------

namespace {

std::vector<std::string> splitCsvLine(const std::string& line) {
    std::string cleaned = line;
    if (!cleaned.empty() && cleaned.back() == '\r') cleaned.pop_back();
    std::vector<std::string> tokens;
    std::stringstream ss(cleaned);
    std::string tok;
    while (std::getline(ss, tok, ',')) tokens.push_back(tok);
    return tokens;
}

} // namespace

std::vector<DiscountFactor> readCurvesFromFile(const std::string& filename, const Date& curveStartDate) {
    std::ifstream f(filename);
    if (!f) throw std::runtime_error("could not open file: " + filename);

    std::string line;
    if (!std::getline(f, line)) throw std::runtime_error("empty file: " + filename);
    std::vector<std::string> header = splitCsvLine(line);
    size_t nPaths = header.size() - 2;

    std::vector<double> yearFractions;
    std::vector<std::vector<double>> pathCols(nPaths);

    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<std::string> row = splitCsvLine(line);
        yearFractions.push_back(std::stod(row[0]));
        for (size_t i = 0; i < nPaths; ++i)
            pathCols[i].push_back(std::max(std::stod(row[2 + i]), 0.0));
    }

    std::vector<DiscountFactor> curves;
    curves.reserve(nPaths);
    for (size_t i = 0; i < nPaths; ++i)
        curves.push_back(DiscountFactor::fromYearFractions(yearFractions, pathCols[i], curveStartDate));
    return curves;
}

// ----------------------------------------------------------------------
// ForwardCurve
// ----------------------------------------------------------------------

ForwardCurve::ForwardCurve(std::vector<double> yearFractions, std::vector<double> forwardRates, Date curveStartDate)
    : curveStartDate_(curveStartDate) {
    if (yearFractions.size() != forwardRates.size())
        throw std::invalid_argument("year_fractions and forward_rates must have the same length");
    if (yearFractions.empty())
        throw std::invalid_argument("at least one year fraction/rate pair is required");

    std::vector<size_t> idx(yearFractions.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return yearFractions[a] < yearFractions[b]; });

    yearFractions_.reserve(idx.size());
    forwardRates_.reserve(idx.size());
    for (size_t i : idx) {
        yearFractions_.push_back(yearFractions[i]);
        forwardRates_.push_back(forwardRates[i]);
    }

    cumIntegral_.reserve(yearFractions_.size());
    double prevT = 0.0, prevF = forwardRates_[0], running = 0.0;
    for (size_t i = 0; i < yearFractions_.size(); ++i) {
        double yf = yearFractions_[i], rate = forwardRates_[i];
        running += 0.5 * (prevF + rate) * (yf - prevT);
        cumIntegral_.push_back(running);
        prevT = yf;
        prevF = rate;
    }
}

ForwardCurve ForwardCurve::fromZeroRates(const std::vector<double>& yearFractions,
                                          const std::vector<double>& zeroRates,
                                          const Date& curveStartDate) {
    if (yearFractions.size() != zeroRates.size())
        throw std::invalid_argument("year_fractions and zero_rates must have the same length");
    if (yearFractions.empty())
        throw std::invalid_argument("at least one year fraction/rate pair is required");

    std::vector<size_t> idx(yearFractions.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return yearFractions[a] < yearFractions[b]; });

    std::vector<double> yfs, zrs;
    yfs.reserve(idx.size());
    zrs.reserve(idx.size());
    for (size_t i : idx) {
        yfs.push_back(yearFractions[i]);
        zrs.push_back(zeroRates[i]);
    }

    std::vector<double> forwardRates;
    forwardRates.reserve(yfs.size());
    double prevT = 0.0, prevF = 0.0, prevIntegral = 0.0;
    bool havePrevF = false;

    for (size_t i = 0; i < yfs.size(); ++i) {
        double t = yfs[i], R = zrs[i];
        double integral = R * t;
        double f;
        if (t == 0.0) {
            f = R; // as t -> 0, the zero rate converges to the instantaneous forward rate
        } else if (!havePrevF) {
            // first pillar has t > 0: assume a flat segment from 0 to t
            f = R;
        } else {
            f = 2.0 * (integral - prevIntegral) / (t - prevT) - prevF;
        }
        forwardRates.push_back(f);
        prevT = t;
        prevF = f;
        prevIntegral = integral;
        havePrevF = true;
    }

    return ForwardCurve(yfs, forwardRates, curveStartDate);
}

double ForwardCurve::forwardRate(double t) const {
    if (t < 0.0) throw std::invalid_argument("t must be >= 0");
    if (t <= yearFractions_.front()) return forwardRates_.front();
    if (t >= yearFractions_.back()) return forwardRates_.back();

    auto it = std::upper_bound(yearFractions_.begin(), yearFractions_.end(), t);
    size_t i = static_cast<size_t>(std::distance(yearFractions_.begin(), it)) - 1;
    double alpha = (t - yearFractions_[i]) / (yearFractions_[i + 1] - yearFractions_[i]);
    return forwardRates_[i] + alpha * (forwardRates_[i + 1] - forwardRates_[i]);
}

double ForwardCurve::calcDF(double t) const {
    if (t < 0.0) throw std::invalid_argument("t must be >= 0");
    if (t == 0.0) return 1.0;

    double integral;
    if (t <= yearFractions_.front()) {
        integral = forwardRates_.front() * t;
    } else if (t >= yearFractions_.back()) {
        integral = cumIntegral_.back() + forwardRates_.back() * (t - yearFractions_.back());
    } else {
        auto it = std::upper_bound(yearFractions_.begin(), yearFractions_.end(), t);
        size_t i = static_cast<size_t>(std::distance(yearFractions_.begin(), it)) - 1;
        double base = cumIntegral_[i];
        double fT = forwardRate(t);
        integral = base + 0.5 * (forwardRates_[i] + fT) * (t - yearFractions_[i]);
    }
    return std::exp(-integral);
}

std::vector<double> ForwardCurve::spotZeroRates(const std::vector<double>& yearFractionsQ) const {
    std::vector<double> rates;
    rates.reserve(yearFractionsQ.size());
    for (double t : yearFractionsQ) {
        if (t < 0.0) throw std::invalid_argument("all dates must be >= 0");
        rates.push_back(t == 0.0 ? forwardRates_.front() : -std::log(calcDF(t)) / t);
    }
    return rates;
}

// ----------------------------------------------------------------------
// FixedLeg
// ----------------------------------------------------------------------

FixedLeg::FixedLeg(Date startDate, double fixedRate, double T, int paymentFrequency, double notional)
    : startDate_(startDate), fixedRate_(fixedRate), T_(T),
      paymentFrequency_(paymentFrequency), notional_(notional) {
    if (T <= 0.0) throw std::invalid_argument("T must be positive");
    if (paymentFrequency <= 0) throw std::invalid_argument("payment_frequency must be positive");
}

std::vector<Date> FixedLeg::paymentDates() const {
    long nPayments = std::lround(T_ * paymentFrequency_);
    std::vector<Date> dates;
    dates.reserve(static_cast<size_t>(nPayments));
    for (long k = 1; k <= nPayments; ++k) {
        long days = std::lround(365.0 * k / paymentFrequency_);
        dates.push_back(startDate_.addDays(days));
    }
    return dates;
}

double FixedLeg::npv(const Date& valuationDate, const DiscountFactor& discountCurve) const {
    double cashflow = notional_ * fixedRate_ / paymentFrequency_;
    double total = 0.0;
    for (const auto& payDate : paymentDates()) {
        if (payDate > valuationDate) {
            total += cashflow * discountCurve.discountFactor(valuationDate, payDate);
        }
    }
    return total;
}

// ----------------------------------------------------------------------
// FloatLeg
// ----------------------------------------------------------------------

FloatLeg::FloatLeg(Date startDate, double spread, DiscountFactor forecastCurve, double T,
                    int paymentFrequency, double notional)
    : startDate_(startDate), spread_(spread), forecastCurve_(std::move(forecastCurve)), T_(T),
      paymentFrequency_(paymentFrequency), notional_(notional) {
    if (T <= 0.0) throw std::invalid_argument("T must be positive");
    if (paymentFrequency <= 0) throw std::invalid_argument("payment_frequency must be positive");
}

std::vector<Date> FloatLeg::paymentDates() const {
    long nPayments = std::lround(T_ * paymentFrequency_);
    std::vector<Date> dates;
    dates.reserve(static_cast<size_t>(nPayments));
    for (long k = 1; k <= nPayments; ++k) {
        long days = std::lround(365.0 * k / paymentFrequency_);
        dates.push_back(startDate_.addDays(days));
    }
    return dates;
}

double FloatLeg::spotRate(const Date& paymentDate) const {
    return forecastCurve_.zeroRate(paymentDate);
}

double FloatLeg::floatRate(const Date& paymentDate) const {
    return spotRate(paymentDate) + spread_;
}

double FloatLeg::npv(const Date& valuationDate, const DiscountFactor& discountCurve) const {
    double total = 0.0;
    for (const auto& payDate : paymentDates()) {
        if (payDate > valuationDate) {
            total += notional_ * floatRate(payDate) / paymentFrequency_
                   * discountCurve.discountFactor(valuationDate, payDate);
        }
    }
    return total;
}

// ----------------------------------------------------------------------
// Swap
// ----------------------------------------------------------------------

Swap::Swap(FixedLeg fixedLeg, FloatLeg floatLeg, std::string payOrRec)
    : fixedLeg_(std::move(fixedLeg)), floatLeg_(std::move(floatLeg)), payOrRec_(std::move(payOrRec)) {
    if (payOrRec_ != "PAY" && payOrRec_ != "REC")
        throw std::invalid_argument("pay_or_rec must be 'PAY' or 'REC'");
}

double Swap::npv(const Date& valuationDate, const DiscountFactor& discountCurve) const {
    double fixedNpv = fixedLeg_.npv(valuationDate, discountCurve);
    double floatNpv = floatLeg_.npv(valuationDate, discountCurve);
    return payOrRec_ == "PAY" ? floatNpv - fixedNpv : fixedNpv - floatNpv;
}

// ----------------------------------------------------------------------
// testSwapIntegrand
// ----------------------------------------------------------------------

std::pair<double, std::vector<double>> testSwapIntegrand(
    const Date& startDate, double fixedRate, double spread, double T,
    const std::vector<DiscountFactor>& curves, int payFrequency, const std::string& payOrRec) {

    double tau = 1.0 / 12.0, lam = 0.02;
    FixedLeg fixedLeg(startDate, fixedRate, T, payFrequency, 1.0);

    NumericalIntegrator ig(Integrand::constant(0.0));
    std::vector<double> vals;
    vals.reserve(curves.size());
    for (const auto& c : curves) {
        FloatLeg floatLeg(startDate, spread, c, T, payFrequency, 1.0);
        Swap swap(fixedLeg, floatLeg, payOrRec);
        ig.setSwapNpvIntegrand(swap, c, tau, lam);
        vals.push_back(ig.simpson(T, 100));
    }

    double avgVal = 0.0;
    for (double v : vals) avgVal += v;
    avgVal /= static_cast<double>(vals.size());

    assert(vals.size() == curves.size());
    for (double v : vals) assert(v >= 0.0);

    return { avgVal, vals };
}
