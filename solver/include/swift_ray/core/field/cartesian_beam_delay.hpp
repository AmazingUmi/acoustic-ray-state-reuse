#pragma once

#include <algorithm>
#include <complex>

namespace swift_ray::core {

// Delay of a Cartesian geometric beam at a receiver projected onto a ray
// segment (BELLHOP InfluenceGeoHatCart / InfluenceGeoGaussianCart):
//   tau0 + CMPLX(s*REAL(dtau), MIN(MAX(s,0),1)*AIMAG(dtau)).
// The real delay extrapolates linearly in s, but the imaginary (attenuation)
// part is clamped to the segment, which matters for steep rays whose
// receivers project far outside [0,1].
[[nodiscard]] inline std::complex<double> cartesianBeamDelay(
    const std::complex<double>& left, const std::complex<double>& right,
    double s) {
  const std::complex<double> difference = right - left;
  return left + std::complex<double>{
                    s * difference.real(),
                    std::min(std::max(s, 0.0), 1.0) * difference.imag()};
}

}  // namespace swift_ray::core
