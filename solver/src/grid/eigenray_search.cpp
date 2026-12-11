#include "swift_ray/grid/eigenray_search.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <utility>

#include "eigenray_fan_crossings.hpp"
#include "swift_ray/core/error.hpp"

namespace swift_ray::grid {
namespace {

// A ray together with its crossings of the receiver range. Fan samples borrow
// the caller's path; traced samples own theirs.
struct Sample {
  double angle{};
  const RayPath* path{};
  std::unique_ptr<RayPath> owned;
  std::vector<RangeCrossing> crossings;
};

struct Candidate {
  Eigenray ray;
  std::size_t crossingOrder;
  int direction;
  std::size_t reflections;

  [[nodiscard]] std::span<const ReflectionEvent> reflectionPrefix() const noexcept {
    return std::span{ray.path.events}.first(reflections);
  }
};

[[nodiscard]] bool negative(double value) noexcept { return value < 0.0; }

// Which way m_k bends is read from the predicted slope for forward crossings,
// where that prediction has been checked against traced fans, and from the sign
// of q (the older, orientation-free test) for backward ones.
[[nodiscard]] bool slopeKey(const RangeCrossing& crossing) noexcept {
  return crossing.direction > 0 ? negative(crossing.slope) : negative(crossing.q);
}

// True when the cubic Hermite model of m_k over [a, b] says its extremum stays
// clear of zero: the end misses share a sign and the model never dips below half
// of the smaller end miss. Only used on forward crossings with a finite model.
[[nodiscard]] bool extremumClearOfZero(double angleA, const RangeCrossing& ca,
                                       double angleB, const RangeCrossing& cb) noexcept {
  if (ca.direction <= 0 || !std::isfinite(ca.slope) || !std::isfinite(cb.slope)) {
    return false;
  }
  // A grazing reflection between the rays puts a kink in m_k that the cubic
  // cannot represent.
  if (ca.reflections != cb.reflections) return false;
  const double h = angleB - angleA;
  const double sign = ca.miss < 0.0 ? -1.0 : 1.0;
  const double floor = 0.5 * std::min(std::abs(ca.miss), std::abs(cb.miss));
  for (int i = 1; i < 32; ++i) {
    const double t = i / 32.0;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double value = (2.0 * t3 - 3.0 * t2 + 1.0) * ca.miss +
                         (t3 - 2.0 * t2 + t) * h * ca.slope +
                         (-2.0 * t3 + 3.0 * t2) * cb.miss +
                         (t3 - t2) * h * cb.slope;
    if (sign * value <= floor) return false;
  }
  return true;
}

class Search {
 public:
  Search(Vec2 receiver, const EigenrayTracer& trace,
         const EigenraySearchSettings& settings,
         EigenraySearchStatistics* statistics)
      : receiver_(receiver),
        trace_(trace),
        settings_(settings),
        statistics_(statistics != nullptr ? *statistics : localStatistics_) {}

  std::vector<Eigenray> run(std::span<const RayPath> fan) {
    std::vector<Sample> samples;
    samples.reserve(fan.size());
    for (const RayPath& path : fan) {
      samples.push_back(Sample{.angle = path.launchAngle,
                               .path = &path,
                               .owned = {},
                               .crossings = rangeCrossings(path, receiver_)});
    }
    return run(samples);
  }

  std::vector<Eigenray> run(const std::vector<Sample>& samples) {
    for (const Sample& sample : samples) emitDirectRoots(sample);
    for (std::size_t index = 0U; index + 1U < samples.size(); ++index) {
      processInterval(samples[index], samples[index + 1U], 0U);
    }
    return finish();
  }

 private:
  Sample tracedSample(double angle) {
    Sample sample;
    sample.angle = angle;
    sample.owned = std::make_unique<RayPath>(trace_(angle));
    sample.path = sample.owned.get();
    sample.crossings = rangeCrossings(*sample.path, receiver_);
    ++statistics_.refinementTraces;
    statistics_.refinementPointCount += sample.path->points.size();
    return sample;
  }

  void emit(const Sample& sample, std::size_t crossing) {
    const RangeCrossing& found = sample.crossings[crossing];
    results_.push_back(Candidate{
        Eigenray{*sample.path, found.rightIndex, found.miss}, crossing,
        found.direction, found.reflections});
  }

  [[nodiscard]] bool isDepthHit(double miss) const noexcept {
    return std::abs(miss) <= settings_.depthTolerance;
  }

  void emitDirectRoots(const Sample& sample) {
    for (std::size_t k = 0U; k < sample.crossings.size(); ++k) {
      if (isDepthHit(sample.crossings[k].miss)) {
        emit(sample, k);
      }
    }
  }

  [[nodiscard]] static bool sameStructure(const Sample& a, const Sample& b) {
    if (a.crossings.size() != b.crossings.size()) return false;
    for (std::size_t k = 0U; k < a.crossings.size(); ++k) {
      if (a.crossings[k].direction != b.crossings[k].direction) return false;
    }
    return true;
  }

  // Regula falsi with the Illinois correction and a bisection every fifth
  // step, on the k-th crossing between two rays whose misses differ in sign.
  // Returns false when a traced ray no longer has that crossing (the structure
  // changes inside the bracket); the caller then splits the interval instead.
  bool solveBracket(const Sample& low, const Sample& high, std::size_t k) {
    ++statistics_.brackets;
    double a = low.angle;
    double b = high.angle;
    const double missLow = low.crossings[k].miss;
    const double missHigh = high.crossings[k].miss;
    const int direction = low.crossings[k].direction;
    const bool negativeLow = negative(missLow);
    // Illinois weights affect interpolation only. The retained sample and
    // its true miss determine whether a narrow bracket contains a near hit.
    double weightLow = missLow;
    double weightHigh = missHigh;
    const Sample* best = std::abs(missLow) <= std::abs(missHigh) ? &low : &high;
    Sample bestTraced;
    int side = 0;
    for (std::size_t iteration = 0U;; ++iteration) {
      const double mid = std::midpoint(a, b);
      if (b - a <= settings_.angleTolerance || !(a < mid && mid < b)) {
        if (std::abs(best->crossings[k].miss) <= settings_.jumpTolerance) {
          emit(*best, k);
        } else {
          ++statistics_.discontinuities;
        }
        return true;
      }
      if (iteration == settings_.maxTracesPerSearch) {
        ++statistics_.unconverged;
        return true;
      }
      double c = b - weightHigh * (b - a) / (weightHigh - weightLow);
      if (!(a < c && c < b) || iteration % 5U == 4U) c = mid;
      Sample sample = tracedSample(c);
      if (k >= sample.crossings.size() ||
          sample.crossings[k].direction != direction) {
        return false;
      }
      const double fc = sample.crossings[k].miss;
      if (isDepthHit(fc)) {
        emit(sample, k);
        return true;
      }
      if (std::abs(fc) <= std::abs(best->crossings[k].miss)) {
        bestTraced = std::move(sample);
        best = &bestTraced;
      }
      if (negative(fc) == negativeLow) {
        a = c;
        weightLow = fc;
        if (side == -1) weightHigh *= 0.5;
        side = -1;
      } else {
        b = c;
        weightHigh = fc;
        if (side == 1) weightLow *= 0.5;
        side = 1;
      }
    }
  }

  // Bisect on the slope key to approach an extremum. An interior sample of
  // opposite sign opens a bracket against each endpoint that still misses.
  // An endpoint already on the receiver has no reliable miss sign to bracket.
  void searchExtremum(const Sample& low, const Sample& high, std::size_t k) {
    ++statistics_.extremumSearches;
    double a = low.angle;
    double b = high.angle;
    const RangeCrossing& ca = low.crossings[k];
    const RangeCrossing& cb = high.crossings[k];
    const bool keyLow = slopeKey(ca);
    const bool lowMisses = !isDepthHit(ca.miss);
    const bool highMisses = !isDepthHit(cb.miss);
    for (std::size_t iteration = 0U;
         iteration < settings_.maxTracesPerSearch &&
         b - a > settings_.extremumTolerance;
         ++iteration) {
      const double mid = std::midpoint(a, b);
      if (!(a < mid && mid < b)) return;
      Sample sample = tracedSample(mid);
      if (k >= sample.crossings.size() ||
          sample.crossings[k].direction != ca.direction) {
        return;
      }
      const double missMid = sample.crossings[k].miss;
      if (isDepthHit(missMid)) {
        emit(sample, k);
        return;
      }
      const bool bracketLow = lowMisses && negative(missMid) != negative(ca.miss);
      const bool bracketHigh = highMisses && negative(missMid) != negative(cb.miss);
      if (bracketLow) static_cast<void>(solveBracket(low, sample, k));
      if (bracketHigh) static_cast<void>(solveBracket(sample, high, k));
      if (bracketLow || bracketHigh) return;
      if (slopeKey(sample.crossings[k]) == keyLow) {
        a = mid;
      } else {
        b = mid;
      }
    }
  }

  void processInterval(const Sample& a, const Sample& b, std::size_t level) {
    if (!(a.angle < b.angle)) return;
    if (!sameStructure(a, b)) {
      splitInterval(a, b, level);
      return;
    }
    for (std::size_t k = 0U; k < a.crossings.size(); ++k) {
      const RangeCrossing& ca = a.crossings[k];
      const RangeCrossing& cb = b.crossings[k];
      const bool hitA = isDepthHit(ca.miss);
      const bool hitB = isDepthHit(cb.miss);
      const bool slopeChanges = slopeKey(ca) != slopeKey(cb);
      if (hitA || hitB) {
        // Probe a slope reversal when moving inward from the hit predicts a
        // miss of the opposite sign to the other endpoint. The bracket itself
        // still requires two traced misses on opposite sides of the receiver.
        const double inwardSlope = hitA ? ca.slope : -cb.slope;
        const double otherMiss = hitA ? cb.miss : ca.miss;
        if (hitA != hitB && slopeChanges && std::isfinite(inwardSlope) &&
            inwardSlope != 0.0 && negative(inwardSlope) != negative(otherMiss)) {
          searchExtremum(a, b, k);
        }
        continue;
      }
      if (negative(ca.miss) != negative(cb.miss)) {
        if (!solveBracket(a, b, k)) {
          splitInterval(a, b, level);
          return;
        }
      } else if (slopeChanges) {
        if (settings_.pruneExtrema &&
            extremumClearOfZero(a.angle, ca, b.angle, cb)) {
          ++statistics_.extremumsSkipped;
          continue;
        }
        searchExtremum(a, b, k);
      }
    }
  }

  void splitInterval(const Sample& a, const Sample& b, std::size_t level) {
    if (level >= settings_.maxStructuralLevels ||
        b.angle - a.angle <= settings_.angleTolerance) return;
    const double mid = std::midpoint(a.angle, b.angle);
    if (!(a.angle < mid && mid < b.angle)) return;
    ++statistics_.structuralSplits;
    const Sample middle = tracedSample(mid);
    emitDirectRoots(middle);
    processInterval(a, middle, level + 1U);
    processInterval(middle, b, level + 1U);
  }

  // Adjacent angles can put the same crossing on different segments. Use the
  // traversal order, direction and sequence of boundaries reflected from
  // before the crossing to distinguish separate passages through the range.
  std::vector<Eigenray> finish() {
    std::stable_sort(results_.begin(), results_.end(),
                     [](const Candidate& lhs, const Candidate& rhs) {
                       return lhs.ray.path.launchAngle < rhs.ray.path.launchAngle;
                     });
    std::vector<bool> duplicate(results_.size());
    std::size_t firstNearby = 0U;
    for (std::size_t i = 0U; i < results_.size(); ++i) {
      const Candidate& current = results_[i];
      const double angle = current.ray.path.launchAngle;
      const double tolerance = 1.0e-9 * std::max(1.0, std::abs(angle));
      while (firstNearby < i &&
             angle - results_[firstNearby].ray.path.launchAngle > tolerance) {
        ++firstNearby;
      }
      for (std::size_t j = firstNearby; j < i; ++j) {
        const Candidate& earlier = results_[j];
        if (duplicate[j] || current.crossingOrder != earlier.crossingOrder ||
            current.direction != earlier.direction ||
            !std::ranges::equal(current.reflectionPrefix(), earlier.reflectionPrefix(),
                                {}, &ReflectionEvent::boundary, &ReflectionEvent::boundary)) {
          continue;
        }
        // Keep the more accurate candidate and preserve launch order, including
        // the original order of tied candidates that describe different events.
        duplicate[std::abs(current.ray.miss) < std::abs(earlier.ray.miss) ? j : i] = true;
        break;
      }
    }
    std::vector<Eigenray> unique;
    unique.reserve(results_.size());
    for (std::size_t i = 0U; i < results_.size(); ++i) {
      if (!duplicate[i]) unique.push_back(std::move(results_[i].ray));
    }
    return unique;
  }

  Vec2 receiver_;
  const EigenrayTracer& trace_;
  EigenraySearchSettings settings_;
  EigenraySearchStatistics localStatistics_;
  EigenraySearchStatistics& statistics_;
  std::vector<Candidate> results_;
};

}  // namespace

namespace {

void requireSortedFan(std::span<const RayPath> fan) {
  if (!std::is_sorted(fan.begin(), fan.end(),
                      [](const RayPath& lhs, const RayPath& rhs) {
                        return lhs.launchAngle < rhs.launchAngle;
                      })) {
    throw ValidationError(
        "eigenray search fan must be sorted by launch angle");
  }
}

template <typename Visitor>
void visitRangeCrossings(const RayPath& path, double range,
                         const Visitor& visit) {
  const std::vector<RayState>& points = path.points;
  if (points.size() < 2U) return;
  const double c0 = points.front().soundSpeed;
  std::size_t reflectionsBefore = 0U;  // events ending at or before point i - 1
  for (std::size_t i = 1U; i < points.size(); ++i) {
    while (reflectionsBefore < path.events.size() &&
           path.events[reflectionsBefore].reflectedRayPointIndex + 1U <= i) {
      ++reflectionsBefore;
    }
    const double r0 = points[i - 1U].position.range;
    const double r1 = points[i].position.range;
    int direction = 0;
    if (r0 < range && range <= r1) {
      direction = 1;
    } else if (r0 > range && range >= r1) {
      direction = -1;
    } else {
      continue;
    }
    const double t = (range - r0) / (r1 - r0);
    const double depth =
        points[i - 1U].position.depth +
        t * (points[i].position.depth - points[i - 1U].position.depth);
    const double q = points[i - 1U].dynamicQ[0U] +
                     t * (points[i].dynamicQ[0U] - points[i - 1U].dynamicQ[0U]);
    const double length = std::hypot(r1 - r0, points[i].position.depth -
                                                   points[i - 1U].position.depth);
    const double rangeTangent = (r1 - r0) / length;
    const double slope = (reflectionsBefore % 2U == 0U ? 1.0 : -1.0) * q /
                         (c0 * rangeTangent);
    visit(detail::EigenrayFanCrossings::Crossing{
        i, direction, depth, q, reflectionsBefore, slope});
  }
}

}  // namespace

std::vector<RangeCrossing> rangeCrossings(const RayPath& path, Vec2 receiver) {
  std::vector<RangeCrossing> crossings;
  visitRangeCrossings(path, receiver.range, [&](const auto& crossing) {
    crossings.push_back(crossing.atDepth(receiver.depth));
  });
  return crossings;
}

detail::EigenrayFanCrossings::EigenrayFanCrossings(
    std::span<const RayPath> fan, double range)
    : fan_(fan), range_(range) {
  if (!std::isfinite(range_)) {
    throw ValidationError("eigenray search receiver must be finite");
  }
  requireSortedFan(fan_);
  offsets_.reserve(fan_.size() + 1U);
  offsets_.push_back(0U);
  for (const RayPath& path : fan_) {
    visitRangeCrossings(path, range_, [&](const Crossing& crossing) {
      crossings_.push_back(crossing);
    });
    offsets_.push_back(crossings_.size());
  }
}

std::vector<Eigenray> detail::EigenrayFanCrossings::find(
    double depth, const EigenrayTracer& trace,
    const EigenraySearchSettings& settings,
    EigenraySearchStatistics* statistics) const {
  if (!trace) throw ValidationError("eigenray search requires a tracer");
  if (!std::isfinite(depth)) {
    throw ValidationError("eigenray search receiver must be finite");
  }
  std::vector<Sample> samples;
  samples.reserve(fan_.size());
  for (std::size_t i = 0U; i < fan_.size(); ++i) {
    Sample sample;
    sample.angle = fan_[i].launchAngle;
    sample.path = &fan_[i];
    sample.crossings.reserve(offsets_[i + 1U] - offsets_[i]);
    for (std::size_t k = offsets_[i]; k < offsets_[i + 1U]; ++k) {
      sample.crossings.push_back(crossings_[k].atDepth(depth));
    }
    samples.push_back(std::move(sample));
  }
  Search search(Vec2{.range = range_, .depth = depth}, trace, settings,
                statistics);
  return search.run(samples);
}

std::vector<Eigenray> findEigenrays(Vec2 receiver,
                                    std::span<const RayPath> fan,
                                    const EigenrayTracer& trace,
                                    const EigenraySearchSettings& settings,
                                    EigenraySearchStatistics* statistics) {
  if (!trace) throw ValidationError("eigenray search requires a tracer");
  if (!std::isfinite(receiver.range) || !std::isfinite(receiver.depth)) {
    throw ValidationError("eigenray search receiver must be finite");
  }
  requireSortedFan(fan);
  Search search(receiver, trace, settings, statistics);
  return search.run(fan);
}

}  // namespace swift_ray::grid
