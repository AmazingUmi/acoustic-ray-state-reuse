#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "swift_ray/core/field/arrival.hpp"
#include "swift_ray/core/field/arrival_accumulator.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::core {

struct BroadbandArrivalStorageStatistics {
  std::size_t laneCount{};
  std::size_t nonEmptyLaneCount{};
  std::size_t storedArrivalCount{};
  std::size_t allocatedArrivalSlots{};
  std::size_t logicalArrivalSlots{};
  std::size_t laneHeaderBytes{};
  std::size_t allocatedArrivalBytes{};
  std::size_t memoryFootprintBytes{};
};

// Source-local fused Arrival destination. Each vector owns the ordered Arrival
// sequence for one receiver/frequency lane. The lane headers use the logical
// [range][depth][frequency] layout so all frequency lanes at a fixed receiver
// cell are adjacent:
//   ((range * depthCount) + depth) * frequencyCount + frequency.
class BroadbandArrivalWorkspace {
 public:
  class FrequencyView {
   public:
    [[nodiscard]] double frequency() const noexcept;
    [[nodiscard]] std::size_t depthCount() const noexcept;
    [[nodiscard]] std::size_t rangeCount() const noexcept;
    [[nodiscard]] std::size_t receiverCellCount() const noexcept;
    [[nodiscard]] const ArrivalCapacityPlan& capacity() const noexcept;
    [[nodiscard]] std::size_t flatIndex(std::size_t depthIndex,
                                        std::size_t rangeIndex) const;
    [[nodiscard]] std::span<const Arrival> cellAt(std::size_t cellIndex) const;
    [[nodiscard]] std::span<const Arrival> arrivalsAt(
        std::size_t depthIndex, std::size_t rangeIndex) const;
    [[nodiscard]] std::size_t arrivalCountAt(std::size_t depthIndex,
                                             std::size_t rangeIndex) const;
    [[nodiscard]] std::size_t candidateCount() const noexcept;
    [[nodiscard]] std::size_t appendCount() const noexcept;
    [[nodiscard]] std::size_t mergeCount() const noexcept;
    [[nodiscard]] std::size_t cuspGuardCount() const noexcept;
    [[nodiscard]] std::size_t weakestReplacementCount() const noexcept;
    [[nodiscard]] std::size_t capacityDiscardCount() const noexcept;
    [[nodiscard]] std::size_t saturatedCellCount() const noexcept;

   private:
    friend class BroadbandArrivalWorkspace;
    FrequencyView(const BroadbandArrivalWorkspace& workspace,
                  std::size_t frequencyIndex) noexcept;

    const BroadbandArrivalWorkspace* workspace_{};
    std::size_t frequencyIndex_{};
  };

  BroadbandArrivalWorkspace(
      std::span<const double> frequencies, const ReceiverGrid& receivers,
      std::optional<std::size_t> capacityOverride = std::nullopt);

  [[nodiscard]] std::size_t rangeCount() const noexcept;
  [[nodiscard]] std::size_t depthCount() const noexcept;
  [[nodiscard]] std::size_t frequencyCount() const noexcept;
  [[nodiscard]] std::size_t receiverCellCount() const noexcept;
  [[nodiscard]] std::size_t laneCount() const noexcept;
  [[nodiscard]] double frequency(std::size_t frequencyIndex) const;
  [[nodiscard]] const ArrivalCapacityPlan& capacity() const noexcept;

  void addCandidate(std::size_t frequencyIndex,
                    const ArrivalCandidate& candidate, std::size_t depthIndex,
                    std::size_t rangeIndex,
                    ArrivalAccumulationStatistics& localStatistics);

  // Workers accumulate counters privately while mutating disjoint cells.
  // The executor merges each frequency's counters here only after joining
  // workers, including when moving a partial batch into the final workspace.
  void mergeFrequencyStatistics(std::size_t frequencyIndex,
                                 const ArrivalAccumulationStatistics& statistics);
  [[nodiscard]] const ArrivalAccumulationStatistics& frequencyStatistics(
      std::size_t frequencyIndex) const;

  // Mutable lane accessor for the shared AddArr primitive. Workers may mutate
  // only lanes in their exclusively owned range or depth block.
  [[nodiscard]] std::vector<Arrival>& laneAt(std::size_t rangeIndex,
                                             std::size_t depthIndex,
                                             std::size_t frequencyIndex);
  [[nodiscard]] std::span<const Arrival> laneAt(
      std::size_t rangeIndex, std::size_t depthIndex,
      std::size_t frequencyIndex) const;

  // Read-only, zero-copy projection using the legacy ArrivalWorkspace cell
  // traversal contract (depth-major flat cell indexing).
  [[nodiscard]] FrequencyView frequencyView(std::size_t frequencyIndex) const;

  [[nodiscard]] BroadbandArrivalStorageStatistics storageStatistics() const;

 private:
  [[nodiscard]] std::size_t laneIndex(std::size_t rangeIndex,
                                      std::size_t depthIndex,
                                      std::size_t frequencyIndex) const;

  std::size_t rangeCount_{};
  std::size_t depthCount_{};
  std::vector<double> frequencies_;
  std::vector<ArrivalAccumulationStatistics> frequencyStatistics_;
  ArrivalCapacityPlan capacity_;
  std::size_t logicalArrivalSlots_{};
  std::vector<std::vector<Arrival>> lanes_;
};

}  // namespace swift_ray::core
