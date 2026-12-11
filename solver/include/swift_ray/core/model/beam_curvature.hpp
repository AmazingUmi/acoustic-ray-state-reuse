#pragma once

namespace swift_ray::core {

// ReflectMod.f90 allows the complete dynamic-ray reflection jump to be
// doubled, retained, or suppressed. The ENV sets it on the Cerveny beam
// record, and it applies during tracing across frequencies.
enum class BoundaryCurvatureMode {
  Standard,
  Double,
  Zero,
};

}  // namespace swift_ray::core
