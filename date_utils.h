#pragma once

#include <ostream>
#include <sstream>
#include <iomanip>
#include <stdexcept>

// Minimal proleptic-Gregorian calendar date, standing in for Python's
// datetime.date. Day arithmetic is done via an ordinal day count (Howard
// Hinnant's days_from_civil / civil_from_days algorithms, public domain);
// the ordinal's zero point differs from Python's date.toordinal(), but
// every use in this codebase only ever looks at *differences* of ordinals
// or adds a day offset, so the additive constant is irrelevant.
class Date {
public:
    Date() : year_(1970), month_(1), day_(1) {}

    Date(int year, int month, int day) : year_(year), month_(month), day_(day) {
        if (month < 1 || month > 12)
            throw std::invalid_argument("month must be in [1, 12]");
        if (day < 1 || day > 31)
            throw std::invalid_argument("day must be in [1, 31]");
    }

    int year() const { return year_; }
    int month() const { return month_; }
    int day() const { return day_; }

    long toOrdinal() const { return daysFromCivil(year_, month_, day_); }

    static Date fromOrdinal(long ordinal) {
        int y;
        unsigned m, d;
        civilFromDays(ordinal, y, m, d);
        return Date(y, static_cast<int>(m), static_cast<int>(d));
    }

    Date addDays(long days) const { return fromOrdinal(toOrdinal() + days); }

    // Day-count difference: (*this - other), in days.
    long operator-(const Date& other) const { return toOrdinal() - other.toOrdinal(); }

    bool operator<(const Date& o)  const { return toOrdinal() <  o.toOrdinal(); }
    bool operator<=(const Date& o) const { return toOrdinal() <= o.toOrdinal(); }
    bool operator>(const Date& o)  const { return toOrdinal() >  o.toOrdinal(); }
    bool operator>=(const Date& o) const { return toOrdinal() >= o.toOrdinal(); }
    bool operator==(const Date& o) const { return toOrdinal() == o.toOrdinal(); }
    bool operator!=(const Date& o) const { return toOrdinal() != o.toOrdinal(); }

    std::string toString() const {
        std::ostringstream oss;
        oss << std::setfill('0') << std::setw(4) << year_ << "-"
            << std::setw(2) << month_ << "-" << std::setw(2) << day_;
        return oss.str();
    }

private:
    int year_, month_, day_;

    // Adapted from http://howardhinnant.github.io/date_algorithms.html (public domain).
    static long daysFromCivil(int y, unsigned m, unsigned d) {
        y -= m <= 2;
        const long era = (y >= 0 ? y : y - 399) / 400;
        const unsigned yoe = static_cast<unsigned>(y - era * 400);          // [0, 399]
        const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1; // [0, 365]
        const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;         // [0, 146096]
        return era * 146097 + static_cast<long>(doe) - 719468;
    }

    static void civilFromDays(long z, int& y, unsigned& m, unsigned& d) {
        z += 719468;
        const long era = (z >= 0 ? z : z - 146096) / 146097;
        const unsigned doe = static_cast<unsigned>(z - era * 146097);                  // [0, 146096]
        const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;     // [0, 399]
        const long yy = static_cast<long>(yoe) + era * 400;
        const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);                   // [0, 365]
        const unsigned mp = (5 * doy + 2) / 153;                                        // [0, 11]
        d = doy - (153 * mp + 2) / 5 + 1;                                               // [1, 31]
        m = mp + (mp < 10 ? 3 : -9);                                                    // [1, 12]
        y = static_cast<int>(yy + (m <= 2));
    }
};

inline std::ostream& operator<<(std::ostream& os, const Date& d) {
    return os << d.toString();
}
