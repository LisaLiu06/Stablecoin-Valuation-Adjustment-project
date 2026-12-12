#pragma once

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

inline void checkTrue(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

inline void checkNear(double a, double b, double tol, const std::string& msg) {
    if (!(std::fabs(a - b) < tol)) {
        std::ostringstream oss;
        oss << msg << " (got " << a << ", expected " << b
            << ", |diff|=" << std::fabs(a - b) << ", tol=" << tol << ")";
        throw std::runtime_error("CHECK FAILED: " + oss.str());
    }
}

// Runs fn(), printing [PASS]/[FAIL] for `name`. Returns true on success.
template <typename Func>
inline bool runTest(const std::string& name, Func&& fn) {
    try {
        fn();
        std::cout << "[PASS] " << name << "\n";
        return true;
    } catch (const std::exception& e) {
        std::cout << "[FAIL] " << name << ": " << e.what() << "\n";
        return false;
    }
}
