# C++ port of discount_factor.py / hull_white.py / numerical_integration.py

## Layout

| Python                       | C++ header/source                                  |
|-------------------------------|-----------------------------------------------------|
| `discount_factor.py`          | `discount_factor.h` / `discount_factor.cpp`         |
| `numerical_integration.py`    | `numerical_integration.h` / `numerical_integration.cpp` |
| `hull_white.py`                | `hull_white.h` / `hull_white.cpp`                    |
| *(no equivalent — `datetime.date`)* | `date_utils.h` (`Date` class)                  |

Test executables, one per module (mirroring the Python `test_*` functions),
each with its own `main()`:

- `test_discount_factor.cpp` — Black-Scholes, ForwardCurve, FixedLeg, FloatLeg, Swap
- `test_numerical_integration.cpp` — Integrand factories/operators, composite integrand, swap NPV integrand
- `test_hull_white.cpp` — HullWhite1F simulation, CSV save/reload, `readCurvesFromFile` round-trip

`test_utils.h` has two small helpers (`checkTrue`, `checkNear`) standing in
for Python's `assert`, plus a `runTest` wrapper that prints `[PASS]`/`[FAIL]`
per test and never aborts the whole run on one failure.

## Building

No compiler was available in the environment this was written in, so this
has **not** been compiled or run — treat it as reviewed-but-unverified C++17
and compile it before relying on it.

With CMake:
```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Or directly with g++ (no CMake needed):
```sh
g++ -std=c++17 -O2 -Wall -Wextra -o test_discount_factor.exe discount_factor.cpp numerical_integration.cpp test_discount_factor.cpp
g++ -std=c++17 -O2 -Wall -Wextra -o test_numerical_integration.exe discount_factor.cpp numerical_integration.cpp test_numerical_integration.cpp
g++ -std=c++17 -O2 -Wall -Wextra -o test_hull_white.exe discount_factor.cpp numerical_integration.cpp hull_white.cpp test_hull_white.cpp
```
(`discount_factor.cpp` needs `numerical_integration.cpp` linked in too,
since `testSwapIntegrand` uses `NumericalIntegrator`.)

## Design notes / deviations from the Python originals

- **Dates**: Python's `datetime.date` is replaced by a small `Date` class
  (`date_utils.h`) using Howard Hinnant's civil-calendar day-count
  algorithm. Its internal ordinal's zero point differs from Python's
  `date.toordinal()`, but every use in this codebase only ever takes
  *differences* of ordinals or adds a day offset, so that's inconsequential.
- **Value semantics**: `DiscountFactor`, `ForwardCurve`, `FixedLeg`,
  `FloatLeg`, and `Swap` are immutable value types (copies are cheap —
  a handful of vectors/doubles). Where Python holds a shared reference
  (e.g. `FloatLeg.forecast_curve`, `Swap`'s two legs), the C++ classes hold
  a copy instead. Since none of these types mutate after construction in
  either language, this is behaviorally equivalent.
- **`DiscountFactor::discountFactorDifference`**: ported byte-for-byte
  faithful to the Python implementation, *including* its known
  discrepancy from its own docstring (it reuses `zeroRateFromYears(t)` for
  both legs instead of looking up the rate at `t+tau`, so it isn't exactly
  `DF(t) - DF(t+tau)` on a sloped curve). Flagged in a comment rather than
  silently "fixed", to stay a faithful conversion.
- **`DiscountFactor::fromYearFractions`**: requires an explicit
  `originDate` (Python defaults to `date.today()` when omitted) — C++ has
  no direct standard-library equivalent used elsewhere in this port, and a
  demo-only default isn't worth adding.
- **Random numbers**: `HullWhite1F::simulate` uses `std::mt19937` +
  `std::normal_distribution`, seeded the same way Python's
  `random.Random(seed)` is (same seed → same result on repeated runs), but
  the actual bit stream is **not** identical to Python's Mersenne Twister
  + Box-Muller-based `.gauss()` — don't expect the same draws, only the
  same statistical behavior and internal reproducibility.
- **Not ported**: the elaborate `__main__` demo blocks (CSV/LaTeX sweep
  exports, matplotlib plotting) were left out to keep this focused on
  correct logic + tests, per the request. Every class, function, and
  `test_*` regression check from the three modules has a C++ counterpart.
  Say the word if you'd like a demo `main()` added back for any of them.
