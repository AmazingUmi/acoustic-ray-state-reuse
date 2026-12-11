#include "swift_ray/core/numerics/equal_spacing.hpp"
#include "swift_ray/io/environment_parser.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bellhop_records.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/io/source_beam_pattern_reader.hpp"

namespace swift_ray::io {
using namespace swift_ray::core;
namespace {

using bellhop::fail;
using bellhop::kMaximumVectorValues;
using bellhop::parseCount;
using bellhop::parseDouble;
using bellhop::Record;
using bellhop::RecordReader;
using bellhop::requireTokenCount;

constexpr std::size_t kMaximumRayPoints = 2'000'000U;
constexpr std::size_t kMaximumSspPoints = 100'001U;
constexpr double kKilometersToMeters = 1000.0;
constexpr double kDensityInputToSi = 1000.0;

[[nodiscard]] std::vector<double> parseFrequencies(
    const Record& record, const std::string& sourceName) {
  if (record.tokens.empty()) {
    fail(sourceName, record.lineNumber,
         "frequency record requires at least one value");
  }
  std::vector<double> frequencies;
  frequencies.reserve(record.tokens.size());
  for (std::size_t index = 0U; index < record.tokens.size(); ++index) {
    const double frequency =
        parseDouble(record, index, sourceName, "frequency");
    if (frequency <= 0.0) {
      fail(sourceName, record.lineNumber, "frequencies must be positive");
    }
    if (!frequencies.empty() && frequency <= frequencies.back()) {
      fail(sourceName, record.lineNumber,
           "frequencies must be strictly increasing");
    }
    frequencies.push_back(frequency);
  }
  return frequencies;
}

[[nodiscard]] int parsePositiveInt(const Record& record, std::size_t index,
                                   const std::string& sourceName,
                                   std::string_view fieldName) {
  const std::size_t value =
      parseCount(record, index, sourceName, fieldName, false,
                 static_cast<std::size_t>(std::numeric_limits<int>::max()));
  return static_cast<int>(value);
}

void requireExactlyZero(double value, const Record& record,
                        const std::string& sourceName,
                        std::string_view fieldName) {
  if (value != 0.0) {
    fail(sourceName, record.lineNumber,
         std::string(fieldName) +
             " must be zero in the supported flat-boundary subset");
  }
}

[[nodiscard]] std::vector<double> parseVector(RecordReader& reader,
                                              std::size_t count,
                                              std::string_view fieldName,
                                              bool legacySinglePrecision,
                                              double outputScale) {
  const Record record = reader.require(fieldName);
  const std::string& sourceName = reader.sourceName();
  std::vector<double> values;
  values.reserve(count);

  if (record.tokens.size() == count) {
    for (std::size_t index = 0U; index < count; ++index) {
      const double value = parseDouble(record, index, sourceName, fieldName);
      values.push_back(legacySinglePrecision
                           ? static_cast<double>(static_cast<float>(value))
                           : value);
    }
  } else if (count >= 3U && record.tokens.size() == 2U) {
    if (legacySinglePrecision) {
      const float first =
          static_cast<float>(parseDouble(record, 0U, sourceName, fieldName));
      const float last =
          static_cast<float>(parseDouble(record, 1U, sourceName, fieldName));
      const float delta = (last - first) / static_cast<float>(count - 1U);
      for (std::size_t index = 0U; index < count; ++index) {
        values.push_back(
            static_cast<double>(first + static_cast<float>(index) * delta));
      }
    } else {
      const double first = parseDouble(record, 0U, sourceName, fieldName);
      const double last = parseDouble(record, 1U, sourceName, fieldName);
      const double delta = (last - first) / static_cast<double>(count - 1U);
      for (std::size_t index = 0U; index < count; ++index) {
        values.push_back(first + static_cast<double>(index) * delta);
      }
    }
  } else {
    fail(sourceName, record.lineNumber,
         std::string(fieldName) + " requires either " + std::to_string(count) +
             " explicit values or two subtabulation endpoints");
  }

  for (double& value : values) {
    value *= outputScale;
    if (!std::isfinite(value)) {
      fail(sourceName, record.lineNumber,
           std::string(fieldName) + " conversion produced a non-finite value");
    }
  }
  return values;
}

void requireUniformRanges(const std::vector<double>& ranges,
                          const Record& record, const std::string& sourceName) {
  if (ranges.size() < 2U) {
    fail(sourceName, record.lineNumber,
         "Cartesian Cerveny requires at least two receiver ranges");
  }
  const double delta = ranges[1U] - ranges[0U];
  if (!isEquallySpaced(ranges, delta)) {
    fail(sourceName, record.lineNumber,
         "Cartesian Cerveny receiver ranges must be equally spaced");
  }
}

[[nodiscard]] AttenuationUnit parseAttenuationUnit(
    char option, const Record& record, const std::string& sourceName) {
  switch (option) {
    case 'N':
      return AttenuationUnit::NepersPerMeter;
    case 'F':
      return AttenuationUnit::DecibelsPerMeterKilohertz;
    case 'M':
      return AttenuationUnit::DecibelsPerMeter;
    case 'W':
      return AttenuationUnit::DecibelsPerWavelength;
    case 'Q':
      return AttenuationUnit::QualityFactor;
    case 'L':
      return AttenuationUnit::LossParameter;
    default:
      fail(sourceName, record.lineNumber,
           "unknown attenuation unit '" + std::string(1U, option) +
               "'; expected N, F, M, W, Q, or L");
  }
}

[[nodiscard]] RawAttenuation makeAttenuation(
    double value, AttenuationUnit unit, VolumeAttenuationModel volumeModel) {
  return RawAttenuation{.value = value,
                        .unit = unit,
                        .referenceFrequency = 1.0,
                        .powerLawExponent = 1.0,
                        .transitionFrequency = 1.0,
                        .volumeModel = volumeModel};
}

// Fortran list-directed reads leave omitted trailing fields unchanged, so the
// top half-space, SSP and bottom half-space records share one running set of
// (cp, cs, rho, alphaI, betaI) values that starts at (1500, 0, 1, 0, 0).
struct ListDirectedMedium {
  double compressionalSoundSpeed{1500.0};
  double shearSoundSpeed{0.0};
  double density{1.0};
  double compressionalAttenuation{0.0};
  double shearAttenuation{0.0};
};

struct ParsedAcousticHalfSpace {
  double materialDepth{};
  AcousticMaterial material;
};

[[nodiscard]] ParsedAcousticHalfSpace readAcousticHalfSpace(
    RecordReader& reader, AttenuationUnit attenuationUnit,
    VolumeAttenuationModel volumeModel, std::string_view boundaryName,
    ListDirectedMedium& carried) {
  const std::string fieldName =
      std::string(boundaryName) + " acoustic half-space";
  const Record record = reader.require(fieldName);
  const std::string& source = reader.sourceName();
  if (record.tokens.empty() || record.tokens.size() > 6U) {
    fail(source, record.lineNumber, fieldName + " requires 1 to 6 values");
  }
  const double materialDepth =
      parseDouble(record, 0U, source, "half-space depth");
  const auto field = [&](std::size_t index, const char* name, double& stored) {
    if (record.tokens.size() > index) stored = parseDouble(record, index, source, name);
    return stored;
  };
  const double compressionalSoundSpeed = field(
      1U, "half-space compressional sound speed", carried.compressionalSoundSpeed);
  const double shearSoundSpeed =
      field(2U, "half-space shear sound speed", carried.shearSoundSpeed);
  const double densityInput = field(3U, "half-space density", carried.density);
  const double compressionalAttenuation = field(
      4U, "half-space compressional attenuation", carried.compressionalAttenuation);
  const double shearAttenuation =
      field(5U, "half-space shear attenuation", carried.shearAttenuation);
  if (compressionalSoundSpeed <= 0.0 || shearSoundSpeed < 0.0 ||
      densityInput <= 0.0 || compressionalAttenuation < 0.0 ||
      shearAttenuation < 0.0 ||
      (shearSoundSpeed == 0.0 && shearAttenuation != 0.0)) {
    fail(source, record.lineNumber,
         "half-space requires positive compressional speed/density, "
         "non-negative shear speed/attenuation, and zero shear loss "
         "when shear speed is zero");
  }
  return ParsedAcousticHalfSpace{
      .materialDepth = materialDepth,
      .material = AcousticMaterial{
          .compressionalSoundSpeed = compressionalSoundSpeed,
          .shearSoundSpeed = shearSoundSpeed,
          .density = densityInput * kDensityInputToSi,
          .compressionalAttenuation = makeAttenuation(
              compressionalAttenuation, attenuationUnit, volumeModel),
          .shearAttenuation =
              makeAttenuation(shearAttenuation, attenuationUnit, volumeModel)}};
}

struct ParsedGrainSizeHalfSpace {
  double materialDepth{};
  double meanGrainSize{};
};

[[nodiscard]] ParsedGrainSizeHalfSpace readGrainSizeHalfSpace(
    RecordReader& reader, std::string_view boundaryName) {
  const std::string fieldName = std::string(boundaryName) + " grain size";
  const Record record = reader.require(fieldName);
  requireTokenCount(record, 2U, reader.sourceName(), fieldName);
  return ParsedGrainSizeHalfSpace{
      .materialDepth = parseDouble(record, 0U, reader.sourceName(),
                                   "grain-size half-space depth"),
      .meanGrainSize =
          parseDouble(record, 1U, reader.sourceName(), "mean grain size")};
}

[[nodiscard]] bool depthMatches(double value, double bottomDepth) {
  return std::abs(value - bottomDepth) <
         100.0 * static_cast<double>(std::numeric_limits<float>::epsilon());
}

[[nodiscard]] std::filesystem::path boundaryPath(
    const std::filesystem::path& environmentPath, std::string_view extension) {
  std::filesystem::path path = environmentPath;
  path.replace_extension(extension);
  return path;
}

struct ParsedBoundaryFile {
  BoundaryGeometry geometry;
  SharedLongBoundaryMaterials longMaterials;
};

[[nodiscard]] SharedTabulatedReflectionTable readReflectionTable(
    const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw SwiftRayError("unable to open reflection coefficient file: " +
                       path.string());
  }
  RecordReader reader(input, path.string());
  const std::string& source = reader.sourceName();
  const Record countRecord = reader.require("reflection coefficient count");
  requireTokenCount(countRecord, 1U, source, "reflection coefficient count");
  const std::size_t count = parseCount(countRecord, 0U, source,
                                       "reflection coefficient count", false);
  if (count < 2U) {
    fail(source, countRecord.lineNumber,
         "reflection coefficient table requires at least two points");
  }
  TabulatedReflectionTable points;
  points.reserve(count);
  for (std::size_t index = 0U; index < count; ++index) {
    const Record pointRecord = reader.require("reflection coefficient point");
    requireTokenCount(pointRecord, 3U, source, "reflection coefficient point");
    const double angle =
        parseDouble(pointRecord, 0U, source, "reflection coefficient angle");
    const double magnitude = parseDouble(pointRecord, 1U, source,
                                         "reflection coefficient magnitude");
    const double phaseDegrees =
        parseDouble(pointRecord, 2U, source, "reflection coefficient phase");
    if (magnitude < 0.0) {
      fail(source, pointRecord.lineNumber,
           "reflection coefficient magnitude must be non-negative");
    }
    if (!points.empty() && points.back().angleDegrees >= angle) {
      fail(source, pointRecord.lineNumber,
           "reflection coefficient angles must be strictly increasing");
    }
    points.push_back(TabulatedReflectionPoint{
        .angleDegrees = angle,
        .magnitude = magnitude,
        .phaseRadians = (std::numbers::pi / 180.0) * phaseDegrees});
  }
  reader.requireEnd();
  return std::make_shared<const TabulatedReflectionTable>(std::move(points));
}

[[nodiscard]] SharedQuadrilateralSspGrid readQuadrilateralSspGrid(
    const std::filesystem::path& path, std::size_t depthCount) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw SwiftRayError("unable to open quadrilateral SSP file: " +
                       path.string());
  }
  RecordReader reader(input, path.string());
  const std::string& source = reader.sourceName();
  const Record countRecord = reader.require("quadrilateral SSP range count");
  requireTokenCount(countRecord, 1U, source, "quadrilateral SSP range count");
  const std::size_t rangeCount = parseCount(
      countRecord, 0U, source, "quadrilateral SSP range count", false);
  if (rangeCount < 2U) {
    fail(source, countRecord.lineNumber,
         "quadrilateral SSP requires at least two range profiles");
  }
  if (rangeCount > std::numeric_limits<std::size_t>::max() / depthCount) {
    fail(source, countRecord.lineNumber,
         "quadrilateral SSP grid dimensions overflow");
  }
  if (rangeCount * depthCount > kMaximumVectorValues) {
    fail(source, countRecord.lineNumber,
         "quadrilateral SSP grid exceeds the supported sample limit");
  }
  const Record rangesRecord = reader.require("quadrilateral SSP ranges");
  requireTokenCount(rangesRecord, rangeCount, source,
                    "quadrilateral SSP ranges");
  std::vector<double> ranges;
  ranges.reserve(rangeCount);
  for (std::size_t index = 0U; index < rangeCount; ++index) {
    const double rangeKilometers =
        parseDouble(rangesRecord, index, source, "quadrilateral SSP range");
    const double rangeMeters = rangeKilometers * kKilometersToMeters;
    if (!std::isfinite(rangeMeters)) {
      fail(source, rangesRecord.lineNumber,
           "quadrilateral SSP range conversion produced a non-finite value");
    }
    if (!ranges.empty() && ranges.back() >= rangeMeters) {
      fail(source, rangesRecord.lineNumber,
           "quadrilateral SSP ranges must be strictly increasing");
    }
    ranges.push_back(rangeMeters);
  }
  std::vector<double> speeds;
  speeds.reserve(depthCount * rangeCount);
  for (std::size_t depthIndex = 0U; depthIndex < depthCount; ++depthIndex) {
    const Record rowRecord = reader.require("quadrilateral SSP speed row");
    requireTokenCount(rowRecord, rangeCount, source,
                      "quadrilateral SSP speed row");
    for (std::size_t rangeIndex = 0U; rangeIndex < rangeCount; ++rangeIndex) {
      const double speed = parseDouble(rowRecord, rangeIndex, source,
                                       "quadrilateral SSP sound speed");
      if (speed <= 0.0) {
        fail(source, rowRecord.lineNumber,
             "quadrilateral SSP sound speeds must be positive");
      }
      speeds.push_back(speed);
    }
  }
  reader.requireEnd();
  return std::make_shared<const QuadrilateralSspGrid>(
      QuadrilateralSspGrid{.rangesMeters = std::move(ranges),
                           .speedsDepthMajor = std::move(speeds),
                           .depthCount = depthCount,
                           .rangeCount = rangeCount});
}

[[nodiscard]] ParsedBoundaryFile readBoundaryFile(
    const std::filesystem::path& path, double referenceDepth,
    BoundaryOrientation orientation, AttenuationUnit attenuationUnit,
    VolumeAttenuationModel volumeModel) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw SwiftRayError("unable to open boundary file: " + path.string());
  }

  RecordReader reader(input, path.string());
  const std::string& source = reader.sourceName();
  const Record formatRecord = reader.require("boundary format");
  requireTokenCount(formatRecord, 1U, source, "boundary format");
  const std::string& format = formatRecord.tokens.front();
  if (format == "CS" || format == "CL") {
    fail(source, formatRecord.lineNumber,
         "curvilinear short boundary format must use canonical 'C', not '" +
             format + "'");
  }
  if (format != "L" && format != "LS" && format != "LL" && format != "C") {
    fail(source, formatRecord.lineNumber,
         "only piecewise-linear 'L'/'LS'/'LL' and canonical curvilinear "
         "short format 'C' are supported");
  }
  const bool longFormat = format == "LL";

  const Record countRecord = reader.require("boundary point count");
  requireTokenCount(countRecord, 1U, source, "boundary point count");
  const std::size_t pointCount =
      parseCount(countRecord, 0U, source, "boundary point count");
  if (pointCount < 2U) {
    fail(source, countRecord.lineNumber,
         "piecewise-linear boundary requires at least two points");
  }

  std::vector<Vec2> nodes;
  nodes.reserve(pointCount);
  std::vector<AcousticMaterial> nodeMaterials;
  if (longFormat) {
    nodeMaterials.reserve(pointCount);
  }
  for (std::size_t index = 0U; index < pointCount; ++index) {
    const Record pointRecord = reader.require("boundary point");
    requireTokenCount(pointRecord, longFormat ? 7U : 2U, source,
                      "boundary point");
    const double range =
        parseDouble(pointRecord, 0U, source, "boundary range") *
        kKilometersToMeters;
    const double depth = parseDouble(pointRecord, 1U, source, "boundary depth");
    if (!std::isfinite(range)) {
      fail(source, pointRecord.lineNumber,
           "boundary range conversion produced a non-finite value");
    }
    if (!nodes.empty() && nodes.back().range >= range) {
      fail(source, pointRecord.lineNumber,
           "boundary ranges must be strictly increasing");
    }
    if (orientation == BoundaryOrientation::Upper && depth < referenceDepth) {
      fail(source, pointRecord.lineNumber,
           "top boundary depth must not be above the first SSP depth");
    }
    if (orientation == BoundaryOrientation::Lower && depth > referenceDepth) {
      fail(source, pointRecord.lineNumber,
           "bottom boundary depth must not be below the last SSP depth");
    }
    nodes.push_back(Vec2{.range = range, .depth = depth});
    if (longFormat) {
      const double compressionalSoundSpeed = parseDouble(
          pointRecord, 2U, source, "boundary compressional sound speed");
      const double shearSoundSpeed =
          parseDouble(pointRecord, 3U, source, "boundary shear sound speed");
      const double densityInput =
          parseDouble(pointRecord, 4U, source, "boundary material density");
      const double compressionalAttenuation = parseDouble(
          pointRecord, 5U, source, "boundary compressional attenuation");
      const double shearAttenuation =
          parseDouble(pointRecord, 6U, source, "boundary shear attenuation");
      if (compressionalSoundSpeed <= 0.0 || shearSoundSpeed < 0.0 ||
          densityInput <= 0.0 || compressionalAttenuation < 0.0 ||
          shearAttenuation < 0.0 ||
          (shearSoundSpeed == 0.0 && shearAttenuation != 0.0)) {
        fail(source, pointRecord.lineNumber,
             "long-format boundary requires positive compressional speed/"
             "density, non-negative shear speed/attenuation, and zero shear "
             "loss when shear speed is zero");
      }
      nodeMaterials.push_back(AcousticMaterial{
          .compressionalSoundSpeed = compressionalSoundSpeed,
          .shearSoundSpeed = shearSoundSpeed,
          .density = densityInput * kDensityInputToSi,
          .compressionalAttenuation = makeAttenuation(
              compressionalAttenuation, attenuationUnit, volumeModel),
          .shearAttenuation =
              makeAttenuation(shearAttenuation, attenuationUnit, volumeModel)});
    }
  }
  reader.requireEnd();
  BoundaryGeometry geometry =
      format == "C" ? BoundaryGeometry::curvilinear(std::move(nodes),
                                                    referenceDepth, orientation)
                    : BoundaryGeometry::piecewiseLinear(
                          std::move(nodes), referenceDepth, orientation);
  SharedLongBoundaryMaterials longMaterials;
  if (longFormat) {
    longMaterials = std::make_shared<const std::vector<AcousticMaterial>>(
        std::move(nodeMaterials));
  }
  return ParsedBoundaryFile{.geometry = std::move(geometry),
                            .longMaterials = std::move(longMaterials)};
}

struct ParsedRunType {
  SimulationRunMode runMode{};
  ReceiverGridLayout receiverLayout{ReceiverGridLayout::Rectilinear};
  SourceGeometry sourceGeometry{SourceGeometry::Point};
  CervenyCoordinateSystem cervenyCoordinateSystem{};
  BeamFamily beamFamily{};
  bool usesSourceBeamPattern{};
};

[[nodiscard]] ParsedRunType canonicalRunType(const Record& record,
                                             const std::string& sourceName,
                                             SimulationValidationScope validationScope,
                                             bool deferSupport = false) {
  requireTokenCount(record, 1U, sourceName, "run type");
  std::string runType = record.tokens.front();
  if (runType.size() > 7U) {
    fail(sourceName, record.lineNumber, "run type exceeds seven characters");
  }
  runType.resize(7U, ' ');
  // A blank or '^' beam letter is BELLHOP's default Cartesian geometric hat
  // for arrivals and eigenrays as well as for TL.
  if ((runType[0U] == 'A' || runType[0U] == 'E') &&
      (runType[1U] == ' ' || runType[1U] == '^')) {
    runType[1U] = 'G';
  }
  if (runType[1U] == 'S' || runType[1U] == 's') {
    fail(sourceName, record.lineNumber,
         "Simple Gaussian beam S/s has been removed; select G/g/B or "
         "Cerveny C/R beams. The first run-type letter S remains "
         "semi-coherent mode");
  }
  const bool commonOptionsValid =
      (runType[2U] == ' ' || runType[2U] == 'O' || runType[2U] == '*') &&
      (runType[3U] == ' ' || runType[3U] == 'R' || runType[3U] == 'X') &&
      (runType[4U] == ' ' || runType[4U] == 'R' || runType[4U] == 'I') &&
      (runType[5U] == ' ' || runType[5U] == '2') && runType[6U] == ' ';
  if (deferSupport && (std::string_view("CISRAE").find(runType[0U]) == std::string_view::npos ||
                       std::string_view("CRGgB^ ").find(runType[1U]) == std::string_view::npos))
    fail(sourceName, record.lineNumber, "unsupported run-type mode or beam letter");
  const bool transmissionLoss =
      (runType[0U] == 'C' || runType[0U] == 'I' || runType[0U] == 'S') &&
      (runType[1U] == 'C' || runType[1U] == 'R' || runType[1U] == 'G' ||
       runType[1U] == 'g' || runType[1U] == 'B' || runType[1U] == '^' ||
       runType[1U] == ' ');
  const bool rayTrace = runType[0U] == 'R' &&
                        (runType[1U] == ' ' || runType[1U] == 'G') &&
                        (runType[4U] == ' ' || runType[4U] == 'R');
  const bool arrivals =
      runType[0U] == 'A' &&
      (runType[1U] == 'G' || runType[1U] == 'g' || runType[1U] == 'B' ||
       (validationScope == SimulationValidationScope::Batch &&
        (runType[1U] == 'C' || runType[1U] == 'R')));
  const bool eigenray =
      runType[0U] == 'E' &&
      (runType[1U] == 'G' || runType[1U] == 'g' || runType[1U] == 'B');
  if (!commonOptionsValid ||
      (!transmissionLoss && !rayTrace && !arrivals && !eigenray && !deferSupport)) {
    fail(sourceName, record.lineNumber,
         "only Cartesian Cerveny 'CC/IC/SC', ray-centered Cerveny "
         "'CR/IR/SR', Cartesian/ray-centered geometric-hat "
         "'CG/IG/SG' or 'Cg/Ig/Sg', "
         "Cartesian geometric-hat '^'/blank aliases, Cartesian "
         "geometric-Gaussian 'CB/IB/SB', "
         "unshifted "
         "point/line-source 'R/RG/RGO' (source geometry R/X), Cartesian geometric "
         "'AG/AB/EG/EB', or ray-centered geometric-hat "
         "'Ag/Eg' run types are supported");
  }
  if (!deferSupport && (arrivals || eigenray)) {
    if (runType[1U] != 'G' && runType[1U] != 'g' && runType[1U] != 'B' &&
        !(arrivals && validationScope == SimulationValidationScope::Batch &&
          (runType[1U] == 'C' || runType[1U] == 'R'))) {
      fail(sourceName, record.lineNumber,
           "arrival and eigenray run types require G, g, or B beams");
    }
  }
  // The irregular ('I') receiver layout is accepted for TL, arrival, and
  // eigenray run types; the grammar above already restricts ray trace 'R'
  // to a blank or 'R' fifth letter.
  const bool irregularReceivers = runType[4U] == 'I';
  const SourceGeometry sourceGeometry =
      runType[3U] == 'X' ? SourceGeometry::Line : SourceGeometry::Point;
  runType[3U] = 'R';
  runType[4U] = 'R';
  runType[5U] = '2';
  SimulationRunMode mode = SimulationRunMode::RayTrace;
  if (runType[0U] == 'A') {
    mode = SimulationRunMode::Arrivals;
  } else if (runType[0U] == 'E') {
    mode = SimulationRunMode::Eigenray;
  } else if (runType[0U] == 'C' || runType[0U] == 'I' || runType[0U] == 'S') {
    switch (runType[0U]) {
      case 'C':
        mode = SimulationRunMode::Coherent;
        break;
      case 'I':
        mode = SimulationRunMode::Incoherent;
        break;
      case 'S':
        mode = SimulationRunMode::SemiCoherent;
        break;
      default:
        fail(sourceName, record.lineNumber,
             "unknown transmission-loss coherence mode");
    }
  }
  BeamFamily beamFamily = BeamFamily::CervenyGaussian;
  CervenyCoordinateSystem coordinateSystem = CervenyCoordinateSystem::Cartesian;
  if (runType[1U] == 'C') {
    beamFamily = BeamFamily::CervenyGaussian;
  } else if (runType[1U] == 'R') {
    beamFamily = BeamFamily::CervenyGaussian;
    coordinateSystem = CervenyCoordinateSystem::RayCentered;
  } else if (!rayTrace && runType[1U] == 'g') {
    beamFamily = BeamFamily::GeometricHat;
    coordinateSystem = CervenyCoordinateSystem::RayCentered;
  } else if ((transmissionLoss || arrivals) && runType[1U] == 'B') {
    beamFamily = BeamFamily::GeometricGaussian;
  } else if (transmissionLoss && runType[1U] != 'C') {
    beamFamily = BeamFamily::GeometricHat;
  } else if (rayTrace && runType[1U] == 'G') {
    beamFamily = BeamFamily::GeometricHat;
  } else if (arrivals || eigenray) {
    beamFamily = runType[1U] == 'G' ? BeamFamily::GeometricHat
                                    : BeamFamily::GeometricGaussian;
  }
  return ParsedRunType{.runMode = mode,
                       .receiverLayout = irregularReceivers
                                             ? ReceiverGridLayout::Irregular
                                             : ReceiverGridLayout::Rectilinear,
                       .sourceGeometry = sourceGeometry,
                       .cervenyCoordinateSystem = coordinateSystem,
                       .beamFamily = beamFamily,
                       .usesSourceBeamPattern = runType[2U] == '*'};
}

}  // namespace

[[nodiscard]] std::optional<ParsedEnvironment> parseEnvironment(
    std::istream& input, std::string sourceName,
    const std::optional<std::filesystem::path>& environmentPath,
    std::optional<std::vector<double>> frequencyOverrideHz,
    LaunchAngleCountPolicy countPolicy, LaunchAngleArithmetic arithmetic,
    std::optional<std::size_t> launchCountOverride,
    const EnvironmentPreFanValidation& preFanValidation,
    SimulationValidationScope validationScope,
    const EnvironmentProductPreFanValidation& productPreFanValidation,
    bool buildSimulationCase,
    const EnvironmentAcousticOverrides& acousticOverrides) {
  RecordReader reader(input, std::move(sourceName));
  const std::string& source = reader.sourceName();

  const Record titleRecord = reader.require("title");
  requireTokenCount(titleRecord, 1U, source, "title");
  std::string title = titleRecord.tokens.front();
  if (title.empty() || title.size() > 71U) {
    fail(source, titleRecord.lineNumber,
         "title must contain between 1 and 71 characters");
  }

  const Record frequencyRecord = reader.require("frequency");
  std::vector<double> environmentFrequencies =
      parseFrequencies(frequencyRecord, source);

  const Record mediaRecord = reader.require("medium count");
  requireTokenCount(mediaRecord, 1U, source, "medium count");
  if (parseCount(mediaRecord, 0U, source, "medium count") != 1U) {
    fail(source, mediaRecord.lineNumber, "only one water medium is supported");
  }

  const Record topOptionsRecord = reader.require("top/SSP options");
  requireTokenCount(topOptionsRecord, 1U, source, "top/SSP options");
  std::string topOptions = topOptionsRecord.tokens.front();
  if (topOptions.size() < 3U || topOptions.size() > 6U) {
    fail(source, topOptionsRecord.lineNumber,
         "top/SSP options must contain between three and six characters");
  }
  topOptions.resize(6U, ' ');
  SspInterpolationKind interpolationKind{};
  switch (topOptions.front()) {
    case 'C':
      interpolationKind = SspInterpolationKind::CLinear;
      break;
    case 'P':
      interpolationKind = SspInterpolationKind::Pchip;
      break;
    case 'N':
      interpolationKind = SspInterpolationKind::N2Linear;
      break;
    case 'S':
      interpolationKind = SspInterpolationKind::CubicSpline;
      break;
    case 'Q':
      interpolationKind = SspInterpolationKind::Quadrilateral;
      break;
    default:
      fail(source, topOptionsRecord.lineNumber,
           "unknown SSP interpolation option '" +
               std::string(1U, topOptions.front()) + "'");
  }
  if ((topOptions[1U] != 'V' && topOptions[1U] != 'R' &&
       topOptions[1U] != 'A' && topOptions[1U] != 'G' &&
       topOptions[1U] != 'F') ||
      (topOptions[3U] != ' ' && topOptions[3U] != 'T' &&
       topOptions[3U] != 'F' && topOptions[3U] != 'B') ||
      (topOptions[4U] != ' ' && topOptions[4U] != '~' &&
       topOptions[4U] != '*') ||
      (topOptions[5U] != ' ' && topOptions[5U] != 'I')) {
    fail(source, topOptionsRecord.lineNumber,
         "only V/R/A/G/F surfaces, N/F/M/W/Q/L attenuation units with "
         "optional T/F/B volume attenuation, and optional boundary "
         "topography are supported");
  }
  const AttenuationUnit attenuationUnit =
      parseAttenuationUnit(topOptions[2U], topOptionsRecord, source);
  VolumeAttenuation volumeAttenuation;
  switch (topOptions[3U]) {
    case ' ':
      volumeAttenuation.model = VolumeAttenuationModel::None;
      break;
    case 'T':
      volumeAttenuation.model = VolumeAttenuationModel::Thorp;
      break;
    case 'F': {
      volumeAttenuation.model = VolumeAttenuationModel::FrancoisGarrison;
      const Record parametersRecord =
          reader.require("Francois-Garrison parameters");
      requireTokenCount(parametersRecord, 4U, source,
                        "Francois-Garrison parameters");
      FrancoisGarrisonParameters parameters{
          .temperatureCelsius = parseDouble(parametersRecord, 0U, source,
                                            "Francois-Garrison temperature"),
          .salinityPsu = parseDouble(parametersRecord, 1U, source,
                                     "Francois-Garrison salinity"),
          .pH =
              parseDouble(parametersRecord, 2U, source, "Francois-Garrison pH"),
          .meanDepthMeters = parseDouble(parametersRecord, 3U, source,
                                         "Francois-Garrison mean depth")};
      if (parameters.temperatureCelsius <= -273.0 ||
          parameters.salinityPsu < 0.0 || parameters.meanDepthMeters < 0.0 ||
          !std::isfinite(parameters.pH)) {
        fail(source, parametersRecord.lineNumber,
             "Francois-Garrison parameters require temperature above -273 C, "
             "non-negative salinity and mean depth, and finite pH");
      }
      volumeAttenuation.parameters = parameters;
      break;
    }
    case 'B': {
      volumeAttenuation.model = VolumeAttenuationModel::Biological;
      const Record countRecord = reader.require("biological layer count");
      requireTokenCount(countRecord, 1U, source, "biological layer count");
      const std::size_t layerCount = parseCount(
          countRecord, 0U, source, "biological layer count", true, 200U);
      BiologicalAttenuationLayers layers;
      layers.reserve(layerCount);
      for (std::size_t index = 0U; index < layerCount; ++index) {
        const Record layerRecord =
            reader.require("biological attenuation layer");
        requireTokenCount(layerRecord, 5U, source,
                          "biological attenuation layer");
        BiologicalAttenuationLayer layer{
            .minimumDepth = parseDouble(layerRecord, 0U, source,
                                        "biological minimum depth"),
            .maximumDepth = parseDouble(layerRecord, 1U, source,
                                        "biological maximum depth"),
            .resonanceFrequency = parseDouble(layerRecord, 2U, source,
                                              "biological resonance frequency"),
            .qualityFactor = parseDouble(layerRecord, 3U, source,
                                         "biological quality factor"),
            .attenuationCoefficientDecibelsPerKilometer = parseDouble(
                layerRecord, 4U, source, "biological attenuation coefficient")};
        if (layer.minimumDepth > layer.maximumDepth ||
            layer.resonanceFrequency <= 0.0 || layer.qualityFactor <= 0.0 ||
            layer.attenuationCoefficientDecibelsPerKilometer < 0.0) {
          fail(source, layerRecord.lineNumber,
               "biological attenuation layers require ordered depths, "
               "positive resonance frequency and quality factor, and a "
               "non-negative attenuation coefficient");
        }
        layers.push_back(layer);
      }
      volumeAttenuation.parameters =
          std::make_shared<const BiologicalAttenuationLayers>(
              std::move(layers));
      break;
    }
  }
  const VolumeAttenuationModel volumeModel = volumeAttenuation.model;
  ListDirectedMedium listDirectedMedium;
  std::optional<ParsedAcousticHalfSpace> topAcousticHalfSpace;
  std::optional<ParsedGrainSizeHalfSpace> topGrainSizeHalfSpace;
  if (topOptions[1U] == 'A') {
    topAcousticHalfSpace =
        readAcousticHalfSpace(reader, attenuationUnit, volumeModel, "top",
                              listDirectedMedium);
  } else if (topOptions[1U] == 'G') {
    topGrainSizeHalfSpace = readGrainSizeHalfSpace(reader, "top");
  }
  const bool hasTopography = topOptions[4U] == '~' || topOptions[4U] == '*';

  const Record waterRecord = reader.require("water-column header");
  requireTokenCount(waterRecord, 3U, source, "water-column header");
  static_cast<void>(parseCount(waterRecord, 0U, source, "water mesh count", true));
  requireExactlyZero(
      parseDouble(waterRecord, 1U, source, "surface RMS roughness"),
      waterRecord, source, "surface RMS roughness");
  const double bottomDepth =
      parseDouble(waterRecord, 2U, source, "bottom depth");

  std::vector<SoundSpeedPoint> soundSpeedPoints;
  soundSpeedPoints.reserve(64U);
  while (true) {
    if (soundSpeedPoints.size() >= kMaximumSspPoints) {
      fail(source, waterRecord.lineNumber,
           "sound-speed profile exceeds the supported point limit");
    }
    const Record pointRecord = reader.require("sound-speed profile point");
    if (pointRecord.tokens.empty() || pointRecord.tokens.size() > 6U) {
      fail(source, pointRecord.lineNumber,
           "a sound-speed profile point requires 1 to 6 values");
    }
    const double depth = parseDouble(pointRecord, 0U, source, "SSP depth");
    // Omitted trailing fields keep the previous record's values (Fortran
    // list-directed read), including those set by the top half-space.
    const auto field = [&](std::size_t index, const char* name, double& stored) {
      if (pointRecord.tokens.size() > index)
        stored = parseDouble(pointRecord, index, source, name);
      return stored;
    };
    const double soundSpeed =
        field(1U, "SSP sound speed", listDirectedMedium.compressionalSoundSpeed);
    const double shearSoundSpeed =
        field(2U, "SSP shear sound speed", listDirectedMedium.shearSoundSpeed);
    const double densityInput =
        field(3U, "SSP density", listDirectedMedium.density);
    const double attenuationValue = field(
        4U, "SSP attenuation", listDirectedMedium.compressionalAttenuation);
    const double shearAttenuation =
        field(5U, "SSP shear attenuation", listDirectedMedium.shearAttenuation);
    // ReadSSP uses only cp, rho and compressional attenuation for water.
    // Keep inherited shear fields for the next half-space. Only an explicit
    // nonzero shear field in this SSP row requests unsupported water physics.
    if ((pointRecord.tokens.size() > 2U && shearSoundSpeed != 0.0) ||
        (pointRecord.tokens.size() > 5U && shearAttenuation != 0.0)) {
      fail(source, pointRecord.lineNumber,
           "the water-column SSP cannot contain shear properties");
    }
    if (densityInput <= 0.0) {
      fail(source, pointRecord.lineNumber, "SSP density must be positive");
    }
    soundSpeedPoints.push_back(SoundSpeedPoint{
        .depth = depth,
        .soundSpeed = soundSpeed,
        .density = densityInput * kDensityInputToSi,
        .attenuation =
            makeAttenuation(attenuationValue, attenuationUnit, volumeModel)});
    if (depthMatches(depth, bottomDepth)) {
      break;
    }
    if (depth > bottomDepth) {
      fail(source, pointRecord.lineNumber,
           "SSP depth passed the declared bottom depth");
    }
  }
  if (soundSpeedPoints.size() < 2U) {
    fail(source, waterRecord.lineNumber,
         "sound-speed profile requires at least two points");
  }
  SharedQuadrilateralSspGrid quadrilateralGrid;
  if (interpolationKind == SspInterpolationKind::Quadrilateral) {
    if (!environmentPath.has_value()) {
      fail(source, topOptionsRecord.lineNumber,
           "quadrilateral SSP requires parseFile so the sibling .ssp file "
           "can be resolved");
    }
    quadrilateralGrid = readQuadrilateralSspGrid(
        boundaryPath(*environmentPath, ".ssp"), soundSpeedPoints.size());
  }

  const double surfaceDepth = soundSpeedPoints.front().depth;
  BoundaryGeometry seaSurfaceGeometry =
      BoundaryGeometry::flat(surfaceDepth, BoundaryOrientation::Upper);
  SharedLongBoundaryMaterials seaSurfaceLongMaterials;
  if (hasTopography) {
    if (!environmentPath.has_value()) {
      fail(source, topOptionsRecord.lineNumber,
           "topography requires parseFile so the sibling .ati file can be "
           "resolved");
    }
    ParsedBoundaryFile boundary = readBoundaryFile(
        boundaryPath(*environmentPath, ".ati"), surfaceDepth,
        BoundaryOrientation::Upper, attenuationUnit, volumeModel);
    seaSurfaceGeometry = std::move(boundary.geometry);
    seaSurfaceLongMaterials = std::move(boundary.longMaterials);
  }
  BoundaryModel seaSurface = BoundaryModel::vacuum(seaSurfaceGeometry);
  if (topOptions[1U] == 'R') {
    seaSurface = BoundaryModel::rigid(std::move(seaSurfaceGeometry));
  } else if (topOptions[1U] == 'A') {
    if (!topAcousticHalfSpace.has_value() ||
        !depthMatches(topAcousticHalfSpace->materialDepth, surfaceDepth)) {
      fail(source, topOptionsRecord.lineNumber,
           "top half-space depth must match the first SSP depth");
    }
    seaSurface = BoundaryModel::acousticHalfSpace(
        std::move(seaSurfaceGeometry), topAcousticHalfSpace->material,
        std::move(seaSurfaceLongMaterials));
  } else if (topOptions[1U] == 'G') {
    if (seaSurfaceLongMaterials || !topGrainSizeHalfSpace.has_value()) {
      fail(source, topOptionsRecord.lineNumber,
           "grain-size surfaces do not support long-format altimetry");
    }
    if (!depthMatches(topGrainSizeHalfSpace->materialDepth, surfaceDepth)) {
      fail(source, topOptionsRecord.lineNumber,
           "top grain-size depth must match the first SSP depth");
    }
    seaSurface = BoundaryModel::grainSizeHalfSpace(
        std::move(seaSurfaceGeometry), topGrainSizeHalfSpace->meanGrainSize);
  } else if (topOptions[1U] == 'F') {
    if (seaSurfaceLongMaterials || !environmentPath.has_value()) {
      fail(source, topOptionsRecord.lineNumber,
           "top tabulated reflection requires short geometry and parseFile "
           "for the sibling .trc file");
    }
    seaSurface = BoundaryModel::tabulatedReflection(
        std::move(seaSurfaceGeometry),
        readReflectionTable(boundaryPath(*environmentPath, ".trc")));
  }

  const Record bottomOptionsRecord = reader.require("bottom options");
  requireTokenCount(bottomOptionsRecord, 2U, source, "bottom options");
  std::string bottomOption = bottomOptionsRecord.tokens.front();
  if (bottomOption.empty() || bottomOption.size() > 2U) {
    fail(source, bottomOptionsRecord.lineNumber,
         "bottom options must contain one or two characters");
  }
  bottomOption.resize(2U, ' ');
  if (bottomOption[1U] != ' ' && bottomOption[1U] != '~' &&
      bottomOption[1U] != '*') {
    fail(source, bottomOptionsRecord.lineNumber,
         "only optional bottom topography '~' or '*' is supported");
  }
  const bool hasBathymetry = bottomOption[1U] == '~' || bottomOption[1U] == '*';
  requireExactlyZero(
      parseDouble(bottomOptionsRecord, 1U, source, "bottom RMS roughness"),
      bottomOptionsRecord, source, "bottom RMS roughness");

  BoundaryGeometry seabedGeometry =
      BoundaryGeometry::flat(bottomDepth, BoundaryOrientation::Lower);
  SharedLongBoundaryMaterials seabedLongMaterials;
  if (hasBathymetry) {
    if (!environmentPath.has_value()) {
      fail(source, bottomOptionsRecord.lineNumber,
           "bathymetry requires parseFile so the sibling .bty file can be "
           "resolved");
    }
    ParsedBoundaryFile boundary = readBoundaryFile(
        boundaryPath(*environmentPath, ".bty"), bottomDepth,
        BoundaryOrientation::Lower, attenuationUnit, volumeModel);
    seabedGeometry = std::move(boundary.geometry);
    seabedLongMaterials = std::move(boundary.longMaterials);
  }

  BoundaryModel seabed = BoundaryModel::rigid(seabedGeometry);
  if (bottomOption[0U] == 'A') {
    const ParsedAcousticHalfSpace acousticHalfSpace =
        readAcousticHalfSpace(reader, attenuationUnit, volumeModel, "bottom",
                              listDirectedMedium);
    if (!depthMatches(acousticHalfSpace.materialDepth, bottomDepth)) {
      fail(source, bottomOptionsRecord.lineNumber,
           "half-space depth must match the declared bottom depth");
    }
    seabed = BoundaryModel::acousticHalfSpace(std::move(seabedGeometry),
                                              acousticHalfSpace.material,
                                              std::move(seabedLongMaterials));
  } else if (bottomOption[0U] == 'G') {
    if (seabedLongMaterials) {
      fail(source, bottomOptionsRecord.lineNumber,
           "grain-size bottoms do not support long-format bathymetry");
    }
    const ParsedGrainSizeHalfSpace grainSizeHalfSpace =
        readGrainSizeHalfSpace(reader, "bottom");
    if (!depthMatches(grainSizeHalfSpace.materialDepth, bottomDepth)) {
      fail(source, bottomOptionsRecord.lineNumber,
           "grain-size depth must match the declared bottom depth");
    }
    seabed = BoundaryModel::grainSizeHalfSpace(
        std::move(seabedGeometry), grainSizeHalfSpace.meanGrainSize);
  } else if (bottomOption[0U] == 'F') {
    if (seabedLongMaterials || !environmentPath.has_value()) {
      fail(source, bottomOptionsRecord.lineNumber,
           "tabulated bottom reflection requires short geometry and "
           "parseFile for the sibling .brc file");
    }
    seabed = BoundaryModel::tabulatedReflection(
        std::move(seabedGeometry),
        readReflectionTable(boundaryPath(*environmentPath, ".brc")));
  } else if (bottomOption[0U] == 'V') {
    seabed = BoundaryModel::vacuum(std::move(seabedGeometry));
  } else if (bottomOption[0U] != 'R') {
    fail(source, bottomOptionsRecord.lineNumber,
         "only vacuum ('V'), rigid ('R'), acoustic ('A'), grain-size ('G'), "
         "and tabulated-reflection ('F') bottoms are supported");
  }

  const Record sourceCountRecord = reader.require("source-depth count");
  requireTokenCount(sourceCountRecord, 1U, source, "source-depth count");
  const std::size_t sourceCount =
      parseCount(sourceCountRecord, 0U, source, "source-depth count");
  std::vector<double> sourceDepths =
      parseVector(reader, sourceCount, "source depths", true, 1.0);

  const Record receiverDepthCountRecord =
      reader.require("receiver-depth count");
  requireTokenCount(receiverDepthCountRecord, 1U, source,
                    "receiver-depth count");
  const std::size_t receiverDepthCount =
      parseCount(receiverDepthCountRecord, 0U, source, "receiver-depth count");
  std::vector<double> receiverDepths =
      parseVector(reader, receiverDepthCount, "receiver depths", true, 1.0);
  // BELLHOP (ReadSzRz) moves source and receiver depths that lie above the
  // first SSP depth or below the declared bottom depth onto that bound; the
  // comparison is made in single precision.
  {
    const float zMin = static_cast<float>(surfaceDepth);
    const float zMax = static_cast<float>(bottomDepth);
    const auto clampToWaterBounds = [zMin, zMax](std::vector<double>& depths) {
      for (double& depth : depths) {
        const float value = static_cast<float>(depth);
        if (value < zMin) depth = static_cast<double>(zMin);
        if (value > zMax) depth = static_cast<double>(zMax);
      }
    };
    clampToWaterBounds(sourceDepths);
    clampToWaterBounds(receiverDepths);
  }

  const Record receiverRangeCountRecord =
      reader.require("receiver-range count");
  requireTokenCount(receiverRangeCountRecord, 1U, source,
                    "receiver-range count");
  const std::size_t receiverRangeCount =
      parseCount(receiverRangeCountRecord, 0U, source, "receiver-range count");
  std::vector<double> receiverRanges =
      parseVector(reader, receiverRangeCount, "receiver ranges", false,
                  kKilometersToMeters);
  const Record runTypeRecord = reader.require("run type");
  const bool overrideRunType = acousticOverrides.runMode || acousticOverrides.beamFamily || acousticOverrides.coordinates;
  const ParsedRunType originalRunType = canonicalRunType(runTypeRecord, source,
                                                        validationScope, overrideRunType);
  ParsedRunType runType = originalRunType;
  if (overrideRunType) {
    Record effectiveRecord = runTypeRecord;
    auto& letters = effectiveRecord.tokens.front();
    letters.resize(7U, ' ');
    if (acousticOverrides.runMode) {
      switch (*acousticOverrides.runMode) {
        case SimulationRunMode::Coherent: letters[0] = 'C'; break;
        case SimulationRunMode::Incoherent: letters[0] = 'I'; break;
        case SimulationRunMode::SemiCoherent: letters[0] = 'S'; break;
        case SimulationRunMode::Arrivals: letters[0] = 'A'; break;
        case SimulationRunMode::RayTrace: letters[0] = 'R'; break;
        case SimulationRunMode::Eigenray: letters[0] = 'E'; break;
      }
    }
    if (acousticOverrides.runMode && !acousticOverrides.beamFamily && !acousticOverrides.coordinates &&
        (letters[1] == ' ' || letters[1] == '^') &&
        (*acousticOverrides.runMode == SimulationRunMode::Arrivals ||
         *acousticOverrides.runMode == SimulationRunMode::Eigenray))
      letters[1] = 'G';
    if (acousticOverrides.beamFamily || acousticOverrides.coordinates) {
      const auto family = acousticOverrides.beamFamily.value_or(originalRunType.beamFamily);
      const auto coordinates = acousticOverrides.coordinates.value_or(originalRunType.cervenyCoordinateSystem);
      letters[1] = family == BeamFamily::CervenyGaussian
                       ? (coordinates == CervenyCoordinateSystem::RayCentered ? 'R' : 'C')
                       : family == BeamFamily::GeometricGaussian ? 'B'
                       : coordinates == CervenyCoordinateSystem::RayCentered ? 'g' : 'G';
    }
    runType = canonicalRunType(effectiveRecord, source, validationScope);
  }
  if (validationScope == SimulationValidationScope::Grid &&
      ((isTransmissionLossMode(runType.runMode) &&
       runType.beamFamily == BeamFamily::CervenyGaussian) ||
      runType.cervenyCoordinateSystem == CervenyCoordinateSystem::RayCentered)) {
    requireUniformRanges(receiverRanges, receiverRangeCountRecord, source);
  }
  if ((runType.beamFamily == BeamFamily::CervenyGaussian ||
       runType.beamFamily == BeamFamily::GeometricHat) &&
      runType.cervenyCoordinateSystem == CervenyCoordinateSystem::RayCentered &&
      runType.receiverLayout == ReceiverGridLayout::Irregular) {
    fail(source, runTypeRecord.lineNumber,
         "ray-centered beam families do not support irregular receiver grids");
  }
  if (runType.receiverLayout == ReceiverGridLayout::Irregular &&
      receiverDepths.size() != receiverRanges.size()) {
    fail(source, runTypeRecord.lineNumber,
         "irregular receiver grid requires equal depth and range counts");
  }

  SourceBeamPattern sourceBeamPattern = SourceBeamPattern::omnidirectional();
  if (runType.usesSourceBeamPattern) {
    if (!environmentPath.has_value()) {
      fail(source, runTypeRecord.lineNumber,
           "source beam pattern run type requires parseFile with a sibling "
           ".sbp file");
    }
    sourceBeamPattern =
        swift_ray::io::readSourceBeamPattern(boundaryPath(*environmentPath, ".sbp"));
  }

  const Record launchCountRecord = reader.require("launch-angle count");
  // BELLHOP reads "Nbeams iSingle" only when the sixth top-option letter is
  // 'I' (then iSingle selects the one beam to trace). Otherwise it reads just
  // Nbeams and ignores anything else on the line.
  std::size_t singleBeamIndex = 0U;
  if (topOptions[5U] == 'I') {
    requireTokenCount(launchCountRecord, 2U, source, "launch-angle count and single-beam index");
    singleBeamIndex =
        parseCount(launchCountRecord, 1U, source, "single-beam index", true);
  }
  const std::size_t requestedLaunchCount =
      launchCountOverride.value_or(parseCount(launchCountRecord, 0U, source, "launch-angle count", true));
  const LaunchAngleCountPolicy effectiveCountPolicy =
      countPolicy == LaunchAngleCountPolicy::RespectInput && requestedLaunchCount == 0U
          ? LaunchAngleCountPolicy::Automatic : countPolicy;
  if (runType.runMode == SimulationRunMode::RayTrace &&
      effectiveCountPolicy == LaunchAngleCountPolicy::Automatic) {
    fail(source, launchCountRecord.lineNumber,
         "--beam-count auto is not supported for R; use a positive --beam-count or env N");
  }

  const Record launchAngleRecord = reader.require("launch-angle endpoints");
  const bool singleRayTraceAngle =
      runType.runMode == SimulationRunMode::RayTrace &&
      requestedLaunchCount == 1U;
  if (singleRayTraceAngle) {
    if (launchAngleRecord.tokens.size() != 1U &&
        launchAngleRecord.tokens.size() != 2U) {
      fail(source, launchAngleRecord.lineNumber,
           "one explicit ray-trace angle requires one angle or an endpoint "
           "pair");
    }
  } else {
    requireTokenCount(launchAngleRecord, 2U, source, "launch-angle endpoints");
  }
  const double minimumLaunchAngleDegrees =
      parseDouble(launchAngleRecord, 0U, source, "minimum launch angle");
  const double maximumLaunchAngleDegrees =
      launchAngleRecord.tokens.size() == 1U
          ? minimumLaunchAngleDegrees
          : parseDouble(launchAngleRecord, 1U, source, "maximum launch angle");
  const double degreesToRadians = std::numbers::pi / 180.0;

  const Record integratorRecord = reader.require("integrator settings");
  requireTokenCount(integratorRecord, 3U, source, "integrator settings");
  double stepLength = parseDouble(integratorRecord, 0U, source, "step length");
  const double depthLimit =
      parseDouble(integratorRecord, 1U, source, "depth box limit");
  const double rangeLimit =
      parseDouble(integratorRecord, 2U, source, "range box limit") *
      kKilometersToMeters;
  if (stepLength < 0.0) {
    fail(source, integratorRecord.lineNumber,
         "step length must be non-negative");
  }
  if (stepLength == 0.0) {
    stepLength = (bottomDepth - surfaceDepth) / 10.0;
  }

  double epsilonMultiplier = 1.0;
  double loopRange = 1.0;
  BeamWidthMode beamWidthMode = BeamWidthMode::MinimumWidth;
  BoundaryCurvatureMode curvatureMode = BoundaryCurvatureMode::Standard;
  std::size_t imageCount = 1U;
  int beamWindow = 1;
  FieldComponent fieldComponent = FieldComponent::Pressure;
  if ((isTransmissionLossMode(originalRunType.runMode) ||
       originalRunType.runMode == SimulationRunMode::Arrivals) &&
      originalRunType.beamFamily == BeamFamily::CervenyGaussian) {
    const Record beamRecord = reader.require("Cerveny beam settings");
    // BELLHOP reads three items (type, epsilon multiplier, loop range) and
    // ignores any further values on the line (e.g. an old iSingle column).
    if (beamRecord.tokens.size() < 3U) {
      requireTokenCount(beamRecord, 3U, source, "Cerveny beam settings");
    }
    const std::string& beamType = beamRecord.tokens.front();
    if (beamType.size() != 2U) {
      fail(source, beamRecord.lineNumber,
           "Cerveny beam type must contain a width and curvature letter");
    }
    switch (beamType[0U]) {
      case 'F':
        beamWidthMode = BeamWidthMode::SpaceFilling;
        break;
      case 'M':
        beamWidthMode = BeamWidthMode::MinimumWidth;
        break;
      case 'W':
        beamWidthMode = BeamWidthMode::Wkb;
        break;
      default:
        fail(source, beamRecord.lineNumber,
             "Cerveny beam width must be one of 'F', 'M', or 'W'");
    }
    switch (beamType[1U]) {
      case 'D':
        curvatureMode = BoundaryCurvatureMode::Double;
        break;
      case 'S':
        curvatureMode = BoundaryCurvatureMode::Standard;
        break;
      case 'Z':
        curvatureMode = BoundaryCurvatureMode::Zero;
        break;
      default:
        fail(source, beamRecord.lineNumber,
             "Cerveny curvature condition must be one of 'D', 'S', or 'Z'");
    }
    epsilonMultiplier =
        parseDouble(beamRecord, 1U, source, "epsilon multiplier");
    loopRange = parseDouble(beamRecord, 2U, source, "beam loop range") *
                kKilometersToMeters;
    if (epsilonMultiplier <= 0.0 || loopRange <= 0.0) {
      fail(source, beamRecord.lineNumber,
           "epsilon multiplier and beam loop range must be positive");
    }

    const Record imageRecord = reader.require("image/window settings");
    // A missing component letter is treated as pressure ('P'); BELLHOP's
    // list-directed read would take it from trailing text and any letter
    // other than V/H selects pressure.
    if (imageRecord.tokens.size() < 2U) {
      requireTokenCount(imageRecord, 2U, source, "image/window settings");
    }
    imageCount = parseCount(imageRecord, 0U, source, "image count", false, 3U);
    beamWindow = parsePositiveInt(imageRecord, 1U, source, "beam window");
    if (imageRecord.tokens.size() < 3U || imageRecord.tokens[2U] == "P") {
      fieldComponent = FieldComponent::Pressure;
    } else if (imageRecord.tokens[2U] == "V") {
      fieldComponent = FieldComponent::Vertical;
    } else if (imageRecord.tokens[2U] == "H") {
      fieldComponent = FieldComponent::Horizontal;
    } else {
      fail(source, imageRecord.lineNumber,
           "field component must be one of 'P', 'V', or 'H'");
    }
  }
  if (runType.beamFamily == BeamFamily::CervenyGaussian &&
      originalRunType.beamFamily != BeamFamily::CervenyGaussian) {
    epsilonMultiplier = 1.0;
    loopRange = 1000.0;
    imageCount = 3U;
    beamWindow = 5;
  }
  const auto traceCurvatureMode = curvatureMode;
  if (acousticOverrides.widthMode) beamWidthMode = *acousticOverrides.widthMode;
  if (runType.beamFamily != BeamFamily::CervenyGaussian) {
    beamWidthMode = BeamWidthMode::MinimumWidth;
    curvatureMode = BoundaryCurvatureMode::Standard;
  }
  const bool pressureTl = isTransmissionLossMode(runType.runMode) && fieldComponent == FieldComponent::Pressure;
  if (acousticOverrides.wkbSourcePhase &&
      (!pressureTl || runType.beamFamily != BeamFamily::CervenyGaussian || beamWidthMode != BeamWidthMode::Wkb))
    throw ValidationError("acoustic.cerveny-wkb-source-phase requires WKB Cerveny pressure");
  if (acousticOverrides.wkbSourcePhase == WkbSourcePhase::Canonical && runType.runMode != SimulationRunMode::Coherent)
    throw ValidationError("acoustic.cerveny-wkb-source-phase canonical requires acoustic.mode C");
  if (acousticOverrides.rcImageNormals &&
      (!pressureTl || runType.beamFamily != BeamFamily::CervenyGaussian ||
       runType.cervenyCoordinateSystem != CervenyCoordinateSystem::RayCentered))
    throw ValidationError("acoustic.cerveny-ray-centered-image-normals requires ray-centered Cerveny pressure");
  if (acousticOverrides.sourceAmplitude) {
    if (!std::isfinite(*acousticOverrides.sourceAmplitude) || *acousticOverrides.sourceAmplitude < 0)
      throw ValidationError("source.amplitude must be finite and nonnegative");
    if (runType.runMode == SimulationRunMode::RayTrace || runType.runMode == SimulationRunMode::Eigenray)
      throw ValidationError("source.amplitude is not supported by acoustic.mode R/E");
    if (runType.runMode == SimulationRunMode::Arrivals && *acousticOverrides.sourceAmplitude != 1)
      throw ValidationError("source.amplitude must be 1 for acoustic.mode A");
  }
  reader.requireEnd();

  Environment environment(
      SoundSpeedProfile(std::move(soundSpeedPoints), interpolationKind,
                        std::move(quadrilateralGrid)),
      seaSurface, seabed, std::move(volumeAttenuation));
  ReceiverGrid receivers(std::move(receiverDepths), std::move(receiverRanges),
                         runType.receiverLayout);
  if (preFanValidation)
    preFanValidation(receivers, runType.beamFamily, runType.cervenyCoordinateSystem);
  std::vector<double> frequencies = frequencyOverrideHz.has_value()
                                        ? std::move(*frequencyOverrideHz)
                                        : std::move(environmentFrequencies);
  if (acousticOverrides.frequencyBand) {
    const auto band = *acousticOverrides.frequencyBand;
    if (!std::isfinite(band.minimumHz) || !std::isfinite(band.maximumHz) || band.minimumHz <= 0 || band.maximumHz < band.minimumHz)
      throw ValidationError("acoustic.frequency-band-hz requires 0 < min <= max");
    for (double frequency : frequencies)
      if (frequency < band.minimumHz || frequency > band.maximumHz)
        throw ValidationError("actual frequency lies outside acoustic.frequency-band-hz");
  }
  if (productPreFanValidation) {
    productPreFanValidation({
        .runMode = runType.runMode,
        .frequencyCount = frequencies.size(),
        .sourceCount = sourceCount,
        .beamFamily = runType.beamFamily,
        .cervenyCoordinateSystem = runType.cervenyCoordinateSystem,
        .receivers = receivers,
        .fieldComponent = fieldComponent,
        .sourceGeometry = runType.sourceGeometry,
        .directionalSource = sourceBeamPattern.isDirectional(),
        .beamWidthMode = beamWidthMode,
        .frequenciesHz = frequencies,
        .environment = environment,
        .sourceDepthsMeters = sourceDepths});
  }
  if (!buildSimulationCase) {
    // An explicit input-policy count is independent of the source's eventual
    // frequency band. Reject its existing limits before source/DSP allocation;
    // Automatic must continue to ignore the input N and plan from final data.
    const bool rayTrace = runType.runMode == SimulationRunMode::RayTrace;
    if (rayTrace || effectiveCountPolicy == LaunchAngleCountPolicy::RespectInput) {
      const auto explicitCount = requestedLaunchCount;
      if (!rayTrace && explicitCount == 1U) {
        throw ValidationError("launch angle count must be at least two unless ray-trace mode explicitly selects one angle");
      }
      if (sourceCount != 0U && explicitCount > kMaximumRunRayCount / sourceCount) {
        throw ValidationError("ray count exceeds the supported run limit");
      }
    }
    return std::nullopt;
  }
  std::vector<Source> sources;
  sources.reserve(sourceDepths.size());
  for (const double sourceDepth : sourceDepths) {
    sources.push_back(Source{.depth = sourceDepth, .amplitude = acousticOverrides.sourceAmplitude.value_or(1.0)});
  }
  SimulationCase simulationCase(
      std::move(environment), std::move(sources), std::move(receivers),
      FrequencyGrid(std::move(frequencies)),
      LaunchFan{
          .minimumAngle = minimumLaunchAngleDegrees * degreesToRadians,
          .maximumAngle = maximumLaunchAngleDegrees * degreesToRadians,
          .explicitLaunchAngleCount =
              requestedLaunchCount == 0U
                  ? std::nullopt
                  : std::optional<std::size_t>(requestedLaunchCount),
          .inputDegreeBounds =
              LaunchAngleDegreeBounds{.minimum = minimumLaunchAngleDegrees,
                                      .maximum = maximumLaunchAngleDegrees},
          .angleArithmetic = arithmetic,
          .countPolicy = effectiveCountPolicy,
          .singleBeamIndex = singleBeamIndex},
      IntegratorSettings{.stepLength = stepLength,
                         .rangeLimit = rangeLimit,
                         .depthLimit = depthLimit,
                         .maximumRayPoints = kMaximumRayPoints},
      std::move(sourceBeamPattern), runType.runMode, runType.beamFamily,
      fieldComponent, curvatureMode, beamWidthMode,
      runType.cervenyCoordinateSystem, runType.sourceGeometry,
      validationScope, traceCurvatureMode);

  return ParsedEnvironment{
      .title = std::move(title),
      .simulationCase = std::move(simulationCase),
      .beam = CartesianCervenyInput{
          .epsilonMultiplier = epsilonMultiplier,
          .loopRange = loopRange,
          .influence = CartesianCervenySettings{.imageCount = imageCount,
                                                .beamWindow = beamWindow,
                                                .fixedImageNormals = acousticOverrides.rcImageNormals == RcImageNormals::Fixed}},
      .traceCurvatureMode = traceCurvatureMode};
}

EnvironmentAcousticOverrides environmentAcousticOverrides(const ResolvedRunConfiguration& configuration) {
  EnvironmentAcousticOverrides overrides;
  const auto& acoustic = configuration.acoustic;
  if (acoustic.mode) {
    switch (*acoustic.mode) {
      case 'C': overrides.runMode = SimulationRunMode::Coherent; break;
      case 'I': overrides.runMode = SimulationRunMode::Incoherent; break;
      case 'S': overrides.runMode = SimulationRunMode::SemiCoherent; break;
      case 'A': overrides.runMode = SimulationRunMode::Arrivals; break;
      case 'R': overrides.runMode = SimulationRunMode::RayTrace; break;
      case 'E': overrides.runMode = SimulationRunMode::Eigenray; break;
      default: throw ValidationError("invalid acoustic.mode");
    }
  }
  if (acoustic.beamMode) {
    const auto mode = *acoustic.beamMode;
    overrides.beamFamily = mode == AcousticBeamMode::Gaussian ? BeamFamily::GeometricGaussian
        : mode == AcousticBeamMode::Hat || mode == AcousticBeamMode::HatRC ? BeamFamily::GeometricHat
        : BeamFamily::CervenyGaussian;
    overrides.coordinates = mode == AcousticBeamMode::HatRC || mode == AcousticBeamMode::RCM ||
        mode == AcousticBeamMode::RCF || mode == AcousticBeamMode::RCW
        ? CervenyCoordinateSystem::RayCentered : CervenyCoordinateSystem::Cartesian;
    if (*overrides.beamFamily == BeamFamily::CervenyGaussian)
      overrides.widthMode = mode == AcousticBeamMode::CCF || mode == AcousticBeamMode::RCF ? BeamWidthMode::SpaceFilling
          : mode == AcousticBeamMode::CCW || mode == AcousticBeamMode::RCW ? BeamWidthMode::Wkb : BeamWidthMode::MinimumWidth;
  }
  if (configuration.program != RunConfigurationProgram::Timeseries)
    overrides.sourceAmplitude = configuration.source.amplitude;
  overrides.frequencyBand = acoustic.frequencyBand;
  overrides.wkbSourcePhase = acoustic.wkbSourcePhase;
  overrides.rcImageNormals = acoustic.rcImageNormals;
  return overrides;
}

ParsedEnvironment EnvironmentParser::parse(
    std::istream& input, std::string sourceName,
    std::optional<std::vector<double>> frequencyOverrideHz,
    LaunchAngleCountPolicy countPolicy, LaunchAngleArithmetic arithmetic,
    std::optional<std::size_t> launchCountOverride,
    EnvironmentPreFanValidation preFanValidation,
    SimulationValidationScope validationScope,
    EnvironmentProductPreFanValidation productPreFanValidation,
    EnvironmentAcousticOverrides acousticOverrides) {
  return *parseEnvironment(input, std::move(sourceName), std::nullopt,
                          std::move(frequencyOverrideHz), countPolicy, arithmetic, launchCountOverride,
                          preFanValidation, validationScope, productPreFanValidation, true, acousticOverrides);
}

ParsedEnvironment EnvironmentParser::parseFile(
    const std::filesystem::path& path,
    std::optional<std::vector<double>> frequencyOverrideHz,
    LaunchAngleCountPolicy countPolicy, LaunchAngleArithmetic arithmetic,
    std::optional<std::size_t> launchCountOverride,
    EnvironmentPreFanValidation preFanValidation,
    SimulationValidationScope validationScope,
    EnvironmentProductPreFanValidation productPreFanValidation,
    EnvironmentAcousticOverrides acousticOverrides) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw SwiftRayError("unable to open environment file: " + path.string());
  }
  return *parseEnvironment(input, path.string(), path,
                          std::move(frequencyOverrideHz), countPolicy, arithmetic, launchCountOverride,
                          preFanValidation, validationScope, productPreFanValidation, true, acousticOverrides);
}

void EnvironmentParser::preflightFile(
    const std::filesystem::path& path,
    std::optional<std::vector<double>> frequencyOverrideHz,
    LaunchAngleCountPolicy countPolicy, LaunchAngleArithmetic arithmetic,
    std::optional<std::size_t> launchCountOverride,
    EnvironmentPreFanValidation preFanValidation,
    SimulationValidationScope validationScope,
    EnvironmentProductPreFanValidation productPreFanValidation,
    EnvironmentAcousticOverrides acousticOverrides) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw SwiftRayError("unable to open environment file: " + path.string());
  }
  static_cast<void>(parseEnvironment(input, path.string(), path,
      std::move(frequencyOverrideHz), countPolicy, arithmetic, launchCountOverride,
      preFanValidation, validationScope, productPreFanValidation, false, acousticOverrides));
}

}  // namespace swift_ray::io
