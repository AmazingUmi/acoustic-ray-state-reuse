#pragma once

#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::core {

void scaleCoherentCartesianPressure(
    FrequencyWorkspace& workspace, const ReceiverGrid& receivers,
    double launchAngleSpacingRadians, double sourceSoundSpeed,
    SourceGeometry sourceGeometry = SourceGeometry::Point);

void scaleCoherentGeometricPressure(
    FrequencyWorkspace& workspace, const ReceiverGrid& receivers,
    double launchAngleSpacingRadians, double sourceSoundSpeed,
    SourceGeometry sourceGeometry = SourceGeometry::Point);

[[nodiscard]] FrequencyWorkspace scaleCartesianIntensityToPressure(
    const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
    double launchAngleSpacingRadians, double sourceSoundSpeed,
    SourceGeometry sourceGeometry = SourceGeometry::Point);

[[nodiscard]] FrequencyWorkspace scaleGeometricIntensityToPressure(
    const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
    double launchAngleSpacingRadians, double sourceSoundSpeed,
    SourceGeometry sourceGeometry = SourceGeometry::Point);

void scaleCoherentCartesianPointPressure(FrequencyWorkspace& workspace,
                                         const ReceiverGrid& receivers,
                                         double launchAngleSpacingRadians,
                                         double sourceSoundSpeed);

void scaleCoherentGeometricPointPressure(FrequencyWorkspace& workspace,
                                         const ReceiverGrid& receivers,
                                         double launchAngleSpacingRadians,
                                         double sourceSoundSpeed);

[[nodiscard]] FrequencyWorkspace scaleCartesianPointIntensityToPressure(
    const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
    double launchAngleSpacingRadians, double sourceSoundSpeed);

[[nodiscard]] FrequencyWorkspace scaleGeometricPointIntensityToPressure(
    const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
    double launchAngleSpacingRadians, double sourceSoundSpeed);

}  // namespace swift_ray::core
