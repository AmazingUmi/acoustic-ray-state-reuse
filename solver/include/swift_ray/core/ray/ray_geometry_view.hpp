#pragma once

#include <array>
#include <cstddef>
#include <iterator>
#include <span>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::core {

namespace detail {
// Cold out-of-line failure paths keep the hot accessors small enough to inline.
[[noreturn, gnu::cold, gnu::noinline]] void throwMissingBasis();
[[noreturn, gnu::cold, gnu::noinline]] void throwPointOutOfRange();
}  // namespace detail

// A missing basis is a missing capability, never an implicit zero basis.
class RayBasisView {
 public:
  RayBasisView() = default;
  RayBasisView(std::span<const double> values) : values_(values) {}
  template <std::size_t N>
  RayBasisView(const std::array<double, N>& values) : values_(values) {}
  [[nodiscard, gnu::always_inline]] inline double operator[](std::size_t index) const {
    if (index >= values_.size()) [[unlikely]] detail::throwMissingBasis();
    return values_[index];
  }
  [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
 private:
  std::span<const double> values_;
};

struct RayGeometryPoint {
  Vec2 position;
  Vec2 slowness;
  double soundSpeed{};
  double realTravelTime{};
  RayBasisView dynamicP;
  RayBasisView dynamicQ;
};

// One P or Q basis column inside an array of structs: `width` doubles at
// `base`, consecutive points `stride` bytes apart.
struct RayBasisColumn {
  const double* base{};
  std::size_t stride{};
  std::size_t width{};
  bool operator==(const RayBasisColumn&) const = default;

  template <class T, std::size_t N>
  [[nodiscard]] static RayBasisColumn of(const T* data, std::array<double, N> T::*member) noexcept {
    if (data == nullptr) return {};
    return {(data->*member).data(), sizeof(T), N};
  }
  template <class T>
  [[nodiscard]] static RayBasisColumn of(const T* data, double T::*member) noexcept {
    if (data == nullptr) return {};
    return {&(data->*member), sizeof(T), 1U};
  }
};

// Direct description of point storage: typed pointers to element 0 of each
// column plus byte strides, so a point read is plain address arithmetic that
// the compiler can inline and prune (no per-point indirect call). The four
// scalar columns share `stride`; P/Q basis columns carry their own.
struct RayPointColumns {
  const Vec2* position{};
  const Vec2* slowness{};
  const double* soundSpeed{};
  const double* realTravelTime{};
  std::size_t stride{};
  RayBasisColumn dynamicP;
  RayBasisColumn dynamicQ;
  bool operator==(const RayPointColumns&) const = default;

  // Columns of one array-of-structs (element type T) for the four scalar fields.
  template <class T>
  [[nodiscard]] static RayPointColumns of(const T* data, Vec2 T::*position, Vec2 T::*slowness,
                                          double T::*soundSpeed, double T::*realTravelTime) noexcept {
    if (data == nullptr) return {};
    RayPointColumns columns;
    columns.position = &(data->*position);
    columns.slowness = &(data->*slowness);
    columns.soundSpeed = &(data->*soundSpeed);
    columns.realTravelTime = &(data->*realTravelTime);
    columns.stride = sizeof(T);
    return columns;
  }
};

namespace detail {
template <class T>
[[nodiscard, gnu::always_inline]] inline const T* advanceBytes(const T* base, std::size_t stride, std::size_t index) noexcept {
  return reinterpret_cast<const T*>(reinterpret_cast<const unsigned char*>(base) + index * stride);
}
[[nodiscard, gnu::always_inline]] inline RayBasisView basisAt(const RayBasisColumn& column, std::size_t index) noexcept {
  if (column.base == nullptr) return {};
  return RayBasisView(std::span<const double>(advanceBytes(column.base, column.stride, index), column.width));
}
}  // namespace detail

// The owner must outlive the view and every returned basis span. Reads are pure:
// all interpolation cursors and other query state belong to callers.
class RayGeometryView {
 public:
  class Points {
   public:
    Points() = default;
    Points(const RayPointColumns& columns, std::size_t first, std::size_t count)
        : columns_(columns), first_(first), count_(count) {}
    bool operator==(const Points&) const = default;
    [[nodiscard]] bool sameStorage(const Points& other) const noexcept {
      return columns_ == other.columns_ && first_ == other.first_;
    }
    [[nodiscard]] Points prefix(std::size_t count) const {
      if (count > count_) {
        throw ValidationError("ray geometry prefix exceeds available points");
      }
      return Points(columns_, first_, count);
    }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0U; }
    [[nodiscard]] const unsigned char* realTravelTimeBytes(std::size_t index) const {
      if (index >= count_ || columns_.realTravelTime == nullptr) [[unlikely]] {
        detail::throwPointOutOfRange();
      }
      return reinterpret_cast<const unsigned char*>(columns_.realTravelTime) +
             (first_ + index) * columns_.stride;
    }
    [[nodiscard]] std::size_t scalarStrideBytes() const noexcept { return columns_.stride; }
    [[nodiscard, gnu::always_inline]] inline RayGeometryPoint operator[](std::size_t index) const {
      if (index >= count_ || columns_.position == nullptr) [[unlikely]] detail::throwPointOutOfRange();
      const std::size_t at = first_ + index;
      const std::size_t stride = columns_.stride;
      return RayGeometryPoint{*detail::advanceBytes(columns_.position, stride, at),
                              *detail::advanceBytes(columns_.slowness, stride, at),
                              *detail::advanceBytes(columns_.soundSpeed, stride, at),
                              *detail::advanceBytes(columns_.realTravelTime, stride, at),
                              detail::basisAt(columns_.dynamicP, at),
                              detail::basisAt(columns_.dynamicQ, at)};
    }
    [[nodiscard]] RayGeometryPoint front() const { return (*this)[0U]; }
    [[nodiscard]] RayGeometryPoint back() const { return (*this)[count_ - 1U]; }
    struct Iterator {
      using value_type = RayGeometryPoint;
      using difference_type = std::ptrdiff_t;
      using iterator_category = std::input_iterator_tag;
      const Points* points{};
      std::size_t index{};
      [[nodiscard]] RayGeometryPoint operator*() const { return (*points)[index]; }
      Iterator& operator++() { ++index; return *this; }
      Iterator operator++(int) { auto old = *this; ++*this; return old; }
      bool operator==(const Iterator&) const = default;
    };
    [[nodiscard]] Iterator begin() const { return {this, 0U}; }
    [[nodiscard]] Iterator end() const { return {this, count_}; }
   private:
    RayPointColumns columns_;
    std::size_t first_{};
    std::size_t count_{};
  };

  RayGeometryView(double angle, const RayPointColumns& columns, std::size_t first,
                  std::size_t count,
                  std::span<const StepQuadrature> quadrature,
                  std::span<const ReflectionEvent> reflections,
                  RayTerminationReason termination = RayTerminationReason::ExitedDomain)
      : launchAngle(angle), points(columns, first, count),
        steps(quadrature), events(reflections), terminationReason(termination) {}

  // Source-compatible full-path reference channel; no point copies or archive.
  RayGeometryView(const RayPath& path)
      : RayGeometryView(path.launchAngle, columnsOf(path), 0U, path.points.size(),
                        path.steps, path.events, path.terminationReason) {}

  double launchAngle{};
  Points points;
  std::span<const StepQuadrature> steps;
  // Quadrature steps the owner did not retain (a lossless column never reads them): `steps` is then empty and
  // this is the number of ordinary steps the ray has. Projecting such a ray in a lossy column is rejected.
  std::size_t elidedSteps{};
  std::span<const ReflectionEvent> events;
  RayTerminationReason terminationReason{RayTerminationReason::ExitedDomain};

 private:
  [[nodiscard]] static RayPointColumns columnsOf(const RayPath& path) noexcept {
    RayPointColumns columns = RayPointColumns::of(path.points.data(), &RayState::position,
        &RayState::slowness, &RayState::soundSpeed, &RayState::realTravelTime);
    columns.dynamicP = RayBasisColumn::of(path.points.data(), &RayState::dynamicP);
    columns.dynamicQ = RayBasisColumn::of(path.points.data(), &RayState::dynamicQ);
    return columns;
  }
};

}  // namespace swift_ray::core
