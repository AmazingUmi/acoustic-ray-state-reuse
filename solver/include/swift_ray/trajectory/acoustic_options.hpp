#pragma once

#include <vector>
#include "swift_ray/io/run_configuration.hpp"
#include "swift_ray/trajectory/trajectory_pipeline.hpp"

namespace swift_ray::trajectory {
// Adapt validated, owning configuration values directly to pipeline types.
GatherBeamConfiguration gatherBeamConfiguration(swift_ray::io::AcousticBeamMode mode);
void applyAcousticConfiguration(TrajectoryPipelineOptions& options,
                                const swift_ray::io::RunAcoustic& acoustic);
TrajectoryPipelineOptions makeTrajectoryPipelineOptions(
    const swift_ray::io::ResolvedRunConfiguration& configuration);
// Check explicit CLI controls against the effective beam and primary product,
// including environment-inherited beams, before allocating a launch fan.
void validateGatherComputationOptions(
    const swift_ray::io::ResolvedRunConfiguration& configuration,
    const TrajectoryPipelineOptions& options,
    const swift_ray::io::EnvironmentProductPreFanContext& input);
void finalizeAcousticBeamOptions(TrajectoryPipelineOptions& options);
std::vector<std::string> beamModeLabels(const TrajectoryPipelineOptions& options);
}  // namespace swift_ray::trajectory
