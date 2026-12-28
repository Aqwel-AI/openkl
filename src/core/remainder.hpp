#pragma once

#include <cmath>
#include <limits>
#include <type_traits>

namespace openkl::cpu {

// Floor remainder has the divisor's sign. Only add the divisor when the
// signs differ, so that a representable integer remainder cannot overflow.
template<class T>
T floor_remainder(T x, T y) {
    T remainder;
    if constexpr (std::is_integral_v<T>) {
        if (y == 0 || y == -1) return 0;  // includes INT_MIN % -1
        remainder = x % y;
    } else {
        if (y == 0) return std::numeric_limits<T>::quiet_NaN();
        remainder = std::fmod(x, y);
        if (remainder == 0) return std::copysign(T(0), y);
    }
    if (remainder != 0 && (remainder < 0) != (y < 0)) remainder += y;
    return remainder;
}

} // namespace openkl::cpu
