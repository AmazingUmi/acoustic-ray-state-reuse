#pragma once

#include <filesystem>
#include <iosfwd>
#include <string_view>
#include <vector>

#include "swift_ray/trajectory/trajectory_types.hpp"

namespace swift_ray::trajectory {

// Parses CLI target point string like "5000.0,50.0" or "5000, 50"
[[nodiscard]] TargetPoint parseTargetPoint(std::string_view text);

// Parses target trajectory from an input stream.
// Supports:
//  - CSV / TSV with headers: auto-detects time, range (or x,y), and depth columns by name
//  - CSV / TSV without headers: range, depth[, time]
//  - Strict monotonic time validation and physical range/depth validation
[[nodiscard]] TargetTrajectory parseTrajectoryCsv(std::istream& is);

// Reads target trajectory from a CSV/TSV file
[[nodiscard]] TargetTrajectory readTrajectoryFile(
    const std::filesystem::path& path);

// Queries (startTime, endTime) span of a trajectory. Throws if trajectory is empty.
[[nodiscard]] std::pair<double, double> trajectoryTimeSpan(
    const TargetTrajectory& traj);

// Resamples trajectory linearly if maxTimeStepSeconds > 0.0.
// If maxTimeStepSeconds <= 0.0 or traj has <= 1 points, returns original trajectory.
[[nodiscard]] TargetTrajectory resampleTrajectory(
    const TargetTrajectory& traj, double maxTimeStepSeconds);

// Slices trajectory strictly to the active time span [startTimeSeconds, endTimeSeconds].
// Automatically interpolates boundary spatial points if start/end times fall between waypoints.
// Non-active waypoints outside this window (silence period) are excluded.
[[nodiscard]] TargetTrajectory sliceTrajectory(
    const TargetTrajectory& traj,
    double startTimeSeconds,
    double endTimeSeconds);

// Interpolates target spatial position (range, depth) along the trajectory at a specific timestamp.
[[nodiscard]] TargetPoint interpolateTrajectoryAt(
    const TargetTrajectory& traj,
    double timeSeconds);

// Parses comma-separated or space-separated list of doubles (e.g. "20,40,60,80")
[[nodiscard]] std::vector<double> parseDoubleList(std::string_view text);

// Parses array configuration from a comma-separated depth string
[[nodiscard]] ReceiverArrayConfig parseArrayConfig(std::string_view depthsText);

// Reads array configuration from a file (depth values comma, space or newline separated)
[[nodiscard]] ReceiverArrayConfig readArrayConfigFile(
    const std::filesystem::path& path);

}  // namespace swift_ray::trajectory
