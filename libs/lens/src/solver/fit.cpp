#include "fit.hpp"

#include <cstddef>
#include <numbers>
#include <variant>
#include <vector>

namespace gompeicv::lens {
SolverSolution applyStep(const SolverSolution& solution, const Step& step) {
  SolverSolution next = solution;
  next.intrinsics.fx += step.intrinsics[0];
  next.intrinsics.fy += step.intrinsics[1];
  next.intrinsics.cx += step.intrinsics[2];
  next.intrinsics.cy += step.intrinsics[3];
  std::vector<double> distortionCoefficients =
      std::visit([&](auto const& distortion) { return distortion.distortionCoefficients(); },
                 next.intrinsics.distortion);

  for (std::size_t i = 0; i < distortionCoefficients.size(); ++i) {
    distortionCoefficients[i] +=
        step.intrinsics[kCameraMatrixParameterCount + static_cast<Eigen::Index>(i)];
  }
  std::visit(
      [&]<typename Distortion>(Distortion& distortion) {
        distortion = Distortion::fromCoefficients(distortionCoefficients);
      },
      next.intrinsics.distortion);

  for (std::size_t i = 0; i < step.poses.size(); ++i) {
    auto& [rotation, translation] = next.poses[i];
    rotation += step.poses[i].head<3>();
    translation += step.poses[i].tail<3>();
    if (const double length = rotation.norm(); length > std::numbers::pi) {
      rotation *= 1 - 2 * std::numbers::pi / length;
    }
  }

  return next;
}
}  // namespace gompeicv::lens
