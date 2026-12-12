// Regression tests for hull_white.{h,cpp}, mirroring the Python module's
// test_hull_white / test_save_simulated_paths functions, plus
// discount_factor.py's test_read_curves_from_file (which needs
// HullWhite1F to generate its fixture data, so it lives here rather than
// in test_discount_factor.cpp).

#include "hull_white.h"
#include "discount_factor.h"
#include "test_utils.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <vector>

using namespace std;

namespace {

vector<double> parseCsvDoubles(const string& line) {
    string cleaned = line;
    if (!cleaned.empty() && cleaned.back() == '\r') cleaned.pop_back();
    vector<double> vals;
    stringstream ss(cleaned);
    string tok;
    while (getline(ss, tok, ',')) vals.push_back(stod(tok));
    return vals;
}

} // namespace

void testHullWhite() {
    const double TOL = 1e-6;
    double flatRate = 0.05;
    Date start(2026, 1, 1);
    ForwardCurve curve(vector<double>{0.0}, vector<double>{flatRate}, start);
    double a = 0.1, sigma = 0.01;

    // --- instantaneous_forward recovers the flat rate everywhere ---
    for (double t : {0.0, 0.5, 1.0, 5.0, 10.0}) {
        double f = instantaneousForward(curve, t);
        checkNear(f, flatRate, TOL, "forward rate off at t=" + to_string(t));
    }

    // --- theta(t) matches the closed-form value for a flat curve ---
    // (df/dt = 0 for a flat curve, so theta(t) = a*r + sigma^2/(2a)*(1-exp(-2at)))
    HullWhite1F model(curve, a, sigma);
    for (double t : {0.0, 1.0, 5.0}) {
        double expected = a * flatRate + (sigma * sigma / (2 * a)) * (1 - std::exp(-2 * a * t));
        checkNear(model.theta(t), expected, 1e-4, "theta mismatch at t=" + to_string(t));
    }

    // --- r0 matches the flat rate ---
    checkNear(model.r0(), flatRate, TOL, "r0 should equal the flat short rate");

    // --- Invalid parameters rejected ---
    bool threw = false;
    try { HullWhite1F bad(curve, 0.0, sigma); } catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for non-positive a");

    threw = false;
    try { HullWhite1F bad(curve, a, 0.0); } catch (const std::invalid_argument&) { threw = true; }
    checkTrue(threw, "expected exception for non-positive sigma");

    // --- Monte Carlo: paths start at r0 ---
    double T = 5.0;
    int nSteps = 250, nPaths = 5000;
    HullWhite1F::SimulationResult result = model.simulate(T, nSteps, nPaths, 42u);
    checkTrue(static_cast<int>(result.paths.size()) == nPaths, "unexpected number of paths");
    checkTrue(static_cast<int>(result.paths[0].size()) == nSteps + 1, "unexpected number of steps per path");
    checkNear(result.paths[0][0], flatRate, TOL, "path should start at r0");

    // --- Monte Carlo: zero rates match the flat curve at every time point ---
    checkTrue(static_cast<int>(result.zeroRates.size()) == nSteps + 1, "unexpected number of zero rates");
    for (double r : result.zeroRates) checkNear(r, flatRate, TOL, "zero rates should equal the flat rate");

    // --- Monte Carlo: E[r(T)] converges to f(0,T) == flat_rate ---
    vector<double> rT;
    for (const auto& p : result.paths) rT.push_back(p.back());
    double meanRT = 0.0;
    for (double v : rT) meanRT += v;
    meanRT /= nPaths;
    checkTrue(std::fabs(meanRT - flatRate) < 0.005, "MC mean off: " + to_string(meanRT));

    // --- Paths are stochastic, not identical ---
    set<long long> distinctVals;
    for (double v : rT) distinctVals.insert(static_cast<long long>(std::llround(v * 1e8)));
    checkTrue(distinctVals.size() > 1, "paths should not be identical");

    // --- Per-path realized zero rate curves: one per path, matching simulate()'s own helper ---
    checkTrue(static_cast<int>(result.zeroRateCurves.size()) == nPaths, "unexpected number of zero rate curves");
    checkTrue(static_cast<int>(result.zeroRateCurves[0].size()) == nSteps + 1,
              "unexpected number of steps per zero rate curve");
    double dt = T / nSteps;
    for (int i = 0; i < 5; ++i) {
        vector<double> expectedCurve = realizedZeroRateCurve(result.paths[i], dt);
        checkTrue(result.zeroRateCurves[i] == expectedCurve,
                  "zero rate curve does not match realizedZeroRateCurve");
    }

    // --- Mean realized zero rate at T converges to f(0,T) == flat_rate, like r_T ---
    vector<double> RT;
    for (const auto& c : result.zeroRateCurves) RT.push_back(c.back());
    double meanRT2 = 0.0;
    for (double v : RT) meanRT2 += v;
    meanRT2 /= nPaths;
    checkTrue(std::fabs(meanRT2 - flatRate) < 0.005, "MC mean zero rate off: " + to_string(meanRT2));
}

void testSaveSimulatedPaths() {
    double flatRate = 0.05;
    Date start(2026, 1, 1);
    ForwardCurve curve(vector<double>{0.0}, vector<double>{flatRate}, start);
    HullWhite1F model(curve, 0.1, 0.01);

    double T = 1.0;
    int nSteps = 4, nPaths = 3;
    string filename = "hull_white_test_output.csv";
    model.saveSimulatedPaths(filename, T, nSteps, nPaths, 1u);

    ifstream f(filename);
    checkTrue(static_cast<bool>(f), "could not reopen saved file");

    string headerLine;
    getline(f, headerLine);
    if (!headerLine.empty() && headerLine.back() == '\r') headerLine.pop_back();
    checkTrue(headerLine == "t,zero_rate,path_0,path_1,path_2", "unexpected header: " + headerLine);

    vector<string> rows;
    string line;
    while (getline(f, line)) if (!line.empty()) rows.push_back(line);
    checkTrue(static_cast<int>(rows.size()) == nSteps + 1, "unexpected row count: " + to_string(rows.size()));

    // --- file content matches a fresh simulate() call with the same seed ---
    HullWhite1F::SimulationResult fresh = model.simulate(T, nSteps, nPaths, 1u);
    double dt = T / nSteps;
    for (size_t k = 0; k < rows.size(); ++k) {
        vector<double> vals = parseCsvDoubles(rows[k]);
        checkNear(vals[0], k * dt, 1e-9, "t mismatch at step " + to_string(k));
        checkNear(vals[1], fresh.zeroRates[k], 1e-9, "zero_rate mismatch at step " + to_string(k));
        for (int i = 0; i < nPaths; ++i)
            checkNear(vals[2 + i], fresh.paths[i][k], 1e-9,
                      "path " + to_string(i) + " mismatch at step " + to_string(k));
    }

    f.close();
    std::remove(filename.c_str());
}

void testReadCurvesFromFile() {
    Date start(2026, 1, 1);
    double flatRate = 0.04;
    ForwardCurve curve(vector<double>{0.0}, vector<double>{flatRate}, start);
    HullWhite1F model(curve, 0.1, 0.01);

    double T = 1.0;
    int nSteps = 4, nPaths = 3;
    string filename = "hull_white_read_curves_test.csv";
    model.saveSimulatedPaths(filename, T, nSteps, nPaths, 1u);

    vector<DiscountFactor> curves = readCurvesFromFile(filename, start);
    checkTrue(curves.size() == static_cast<size_t>(nPaths), "unexpected number of curves");

    // --- re-read the file directly to check against ---
    ifstream f(filename);
    string line;
    getline(f, line); // header
    vector<double> yearFractions;
    vector<vector<double>> pathCols(nPaths);
    while (getline(f, line)) {
        if (line.empty()) continue;
        vector<double> vals = parseCsvDoubles(line);
        yearFractions.push_back(vals[0]);
        for (int i = 0; i < nPaths; ++i) pathCols[i].push_back(vals[2 + i]);
    }
    f.close();
    std::remove(filename.c_str());

    for (size_t i = 0; i < curves.size(); ++i) {
        checkTrue(curves[i].originDate() == start, "curve origin date mismatch");
        for (size_t k = 0; k < yearFractions.size(); ++k) {
            Date targetDate = start.addDays(std::lround(yearFractions[k] * 365.0));
            double expected = std::max(pathCols[i][k], 0.0);
            checkNear(curves[i].zeroRate(targetDate), expected, 1e-12,
                      "curve " + to_string(i) + " rate mismatch at t=" + to_string(yearFractions[k]));
        }
    }

    // --- negative rates in the file are floored to 0 ---
    string negFilename = "hull_white_negative_rates_test.csv";
    {
        ofstream out(negFilename);
        out << "t,zero_rate,path_0\n";
        out << "0.0," << flatRate << ",-0.02\n";
        out << "1.0," << flatRate << ",-0.01\n";
        out << "2.0," << flatRate << ",0.03\n";
    }
    vector<DiscountFactor> negCurves = readCurvesFromFile(negFilename, start);
    checkTrue(negCurves.size() == 1, "unexpected number of curves");
    const DiscountFactor& c = negCurves[0];
    checkTrue(c.zeroRate(start) == 0.0, "negative rate at t=0 should be floored to 0");
    checkTrue(c.zeroRate(start.addDays(365)) == 0.0, "negative rate at t=1 should be floored to 0");
    checkTrue(c.zeroRate(start.addDays(730)) == 0.03, "positive rate should be left unchanged");
    std::remove(negFilename.c_str());
}

int main() {
    int failures = 0;
    failures += !runTest("testHullWhite", testHullWhite);
    failures += !runTest("testSaveSimulatedPaths", testSaveSimulatedPaths);
    failures += !runTest("testReadCurvesFromFile", testReadCurvesFromFile);

    cout << "\n";
    if (failures == 0) cout << "All hull_white tests passed.\n";
    else cout << failures << " hull_white test(s) failed.\n";
    return failures == 0 ? 0 : 1;
}
