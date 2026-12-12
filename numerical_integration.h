#pragma once

#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Forward declarations only -- the composite integrand builders are
// implemented in numerical_integration.cpp, which includes the full
// discount_factor.h. This keeps this header free of a dependency on
// discount_factor.h (mirroring the Python original's lazy imports).
class DiscountFactor;
class Swap;

// ----------------------------------------------------------------------
// Integrand: wraps a callable f(x: double) -> double and supports
// composition via arithmetic operators and factory methods.
// ----------------------------------------------------------------------

class Integrand {
public:
    using Func = std::function<double(double)>;

    Integrand() : f_([](double) { return 0.0; }) {}
    explicit Integrand(Func f) : f_(std::move(f)) {}

    double operator()(double x) const { return f_(x); }

    Integrand operator+(const Integrand& other) const {
        Func a = f_, b = other.f_;
        return Integrand([a, b](double x) { return a(x) + b(x); });
    }
    friend Integrand operator+(double c, const Integrand& g) { return Integrand::constant(c) + g; }

    Integrand operator-(const Integrand& other) const {
        Func a = f_, b = other.f_;
        return Integrand([a, b](double x) { return a(x) - b(x); });
    }
    friend Integrand operator-(double c, const Integrand& g) { return Integrand::constant(c) - g; }

    Integrand operator*(const Integrand& other) const {
        Func a = f_, b = other.f_;
        return Integrand([a, b](double x) { return a(x) * b(x); });
    }
    friend Integrand operator*(double c, const Integrand& g) { return Integrand::constant(c) * g; }

    Integrand operator/(double scalar) const {
        Func a = f_;
        return Integrand([a, scalar](double x) { return a(x) / scalar; });
    }

    Integrand operator-() const {
        Func a = f_;
        return Integrand([a](double x) { return -a(x); });
    }

    static Integrand fromFunc(Func f) { return Integrand(std::move(f)); }

    static Integrand constant(double c) { return Integrand([c](double) { return c; }); }

    static Integrand power(double n) { return Integrand([n](double x) { return std::pow(x, n); }); }

    // f(x) = coeffs[0] + coeffs[1]*x + coeffs[2]*x^2 + ...
    static Integrand polynomial(std::vector<double> coeffs) {
        return Integrand([coeffs](double x) {
            double total = 0.0, xp = 1.0;
            for (double c : coeffs) {
                total += c * xp;
                xp *= x;
            }
            return total;
        });
    }

    static Integrand exponential(double rate = 1.0) {
        return Integrand([rate](double x) { return std::exp(rate * x); });
    }

    // Piecewise function over breakpoints b0 < b1 < ... < b_{n-1} with
    // len(breakpoints)+1 callables: funcs[0] for x < b0, funcs[i] for
    // b_{i-1} <= x < b_i, funcs.back() for x >= b_{n-1}.
    static Integrand piecewise(std::vector<double> breakpoints, std::vector<Func> funcs) {
        if (funcs.size() != breakpoints.size() + 1)
            throw std::invalid_argument("need len(breakpoints)+1 functions");
        return Integrand([breakpoints, funcs](double x) {
            for (size_t i = 0; i < breakpoints.size(); ++i)
                if (x < breakpoints[i]) return funcs[i](x);
            return funcs.back()(x);
        });
    }

private:
    Func f_;
};

// ----------------------------------------------------------------------
// NumericalIntegrator: integrates an Integrand (or any plain callable)
// from 0 to T.
// ----------------------------------------------------------------------

class NumericalIntegrator {
public:
    explicit NumericalIntegrator(Integrand f);
    explicit NumericalIntegrator(Integrand::Func f);

    // Replace the current integrand.
    void setIntegrand(Integrand f);
    void setIntegrand(Integrand::Func f);

    // Build and set f(t) = BS(t) * DF_diff(t) * ExpDecay(t), where BS(t)
    // is the Black-Scholes call/put price for an option expiring at T,
    // valued at time t with r = dfCurve.zeroRateFromYears(t); DF_diff(t)
    // = dfCurve.discountFactorDifference(t, tau); ExpDecay(t) =
    // exponentialDecay(t, lam).
    void setCompositeIntegrand(const DiscountFactor& dfCurve, double F, double K, double sigma,
                                double T, double tau, double lam, const std::string& option = "call");

    // Build and set f(t) = max(swap.npv(t), 0) * DF_diff(t) * ExpDecay(t),
    // where t (years from discountCurve.originDate()) is converted
    // internally into a valuation date.
    void setSwapNpvIntegrand(const Swap& swap, const DiscountFactor& discountCurve, double tau, double lam);

    // Composite trapezoidal rule. Error ~ O(h^2), h = T/n.
    double trapezoidal(double T, int n = 1000) const;

    // Composite Simpson's 1/3 rule. Error ~ O(h^4); n must be even.
    double simpson(double T, int n = 1000) const;

    // Gauss-Legendre quadrature on [0, T]. Supported nPoints: 5, 10.
    double gaussLegendre(double T, int nPoints = 10) const;

private:
    Integrand f_;
    static void validate(double T, int n);
};
