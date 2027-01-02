#pragma once

#include <Eigen/Core>
#include <optional>
#include <vector>

#include "gompeicv/lens/solver/solver.hpp"

namespace gompeicv::lens {

// fx, fy, cx and cy. The distortion coefficients come after them.
inline constexpr Eigen::Index kCameraMatrixParameterCount = 4;

// How one picture's errors change with the free intrinsics and with its board pose.
struct LinearView {
  Eigen::MatrixXd intrinsics;  // a column per free intrinsic
  Eigen::MatrixXd pose;        // rotation, 3, then translation, 3
  Eigen::VectorXd errors;
};

// The fit around one solution, as if the errors changed in straight lines. It doesn't depend on
// the damping, so a step that's refused can be tried again with more without a new one.
struct LinearFit {
  std::vector<LinearView> views;
  // The prior, as one more error for each free intrinsic, which changes only with that
  // intrinsic. Both are zero for fx, fy, cx and cy, which have no prior.
  Eigen::VectorXd priorSlopes;
  Eigen::VectorXd priorErrors;
  // Which of the Jacobian's columns the free intrinsics are, and how many it has for all of them.
  std::vector<Eigen::Index> freeColumns;
  Eigen::Index intrinsicCount = 0;
};

// What to add to a solution. Locked intrinsics get exactly zero.
struct Step {
  Eigen::VectorXd intrinsics;  // in the Jacobian's order: fx, fy, cx, cy, then the distortion
  std::vector<Eigen::Vector<double, 6>> poses;  // rotation, then translation
};

// freeColumns are the intrinsics the fit can change, as columns of the Jacobian. There has to
// be at least one. priorWeight is the same as cost's. Nothing if the solution's cost is infinite.
std::optional<LinearFit> linearize(const SolverInput& input, const SolverSolution& solution,
                                   const std::vector<Eigen::Index>& freeColumns,
                                   double priorWeight);

// The step that makes the cost smallest if the errors really changed in straight lines. They
// don't quite, so damping holds the step back: zero is the whole step, and more makes it shorter
// and closer to straight downhill. It's relative to how much each parameter moves the corners,
// so the parameters' units don't matter.
Step dampedStep(const LinearFit& fit, double damping);

}  // namespace gompeicv::lens
