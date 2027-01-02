#include "damped_step.hpp"

#include <Eigen/QR>
#include <cmath>
#include <cstddef>
#include <variant>

#include "gompeicv/lens/lens.hpp"
#include "solver/cost.hpp"
#include "uncertainty/remainder.hpp"

namespace gompeicv::lens {
namespace {

constexpr Eigen::Index kPoseParameterCount = 6;

// The x that makes |matrix x - target| smallest.
Eigen::VectorXd leastSquares(const Eigen::MatrixXd& matrix, const Eigen::VectorXd& target) {
  // The columns' sizes are far apart, so without this some would be taken for zero.
  const Eigen::VectorXd lengths = matrix.colwise().norm();
  const Eigen::MatrixXd scaled = matrix.colwise().normalized();
  const Eigen::VectorXd solution = scaled.colPivHouseholderQr().solve(target);
  // A column of zeros does nothing, so its x is zero, and is left alone.
  return (lengths.array() > 0.0).select(solution.array() / lengths.array(), 0.0);
}

// The picture's pose columns, with the damping's rows under them.
Eigen::MatrixXd dampedPose(const LinearView& view, const double damping) {
  Eigen::MatrixXd damped(view.pose.rows() + kPoseParameterCount, kPoseParameterCount);
  damped << view.pose,
      Eigen::MatrixXd((std::sqrt(damping) * view.pose.colwise().norm()).asDiagonal());
  return damped;
}

}  // namespace

std::optional<LinearFit> linearize(const SolverInput& input, const SolverSolution& solution,
                                   const std::vector<Eigen::Index>& freeColumns,
                                   const double priorWeight) {
  LinearFit fit;
  fit.freeColumns = freeColumns;
  fit.intrinsicCount = intrinsicCount(solution.intrinsics);

  for (std::size_t i = 0; i < input.views.size(); ++i) {
    const BoardView& view = input.views[i];
    const auto [pixels, jacobian] =
        projectWithJacobian(solution.intrinsics, solution.poses[i], view.points);
    const auto errors = cornerErrors(pixels, view.pixels);
    if (!errors.has_value()) {
      return std::nullopt;
    }
    fit.views.push_back({.intrinsics = jacobian(Eigen::placeholders::all, freeColumns),
                         .pose = jacobian.rightCols(kPoseParameterCount),
                         .errors = *errors});
  }

  const std::vector<double> coefficients =
      std::visit([](const auto& distortion) { return distortion.distortionCoefficients(); },
                 solution.intrinsics.distortion);
  const auto freeCount = static_cast<Eigen::Index>(freeColumns.size());
  fit.priorSlopes = Eigen::VectorXd::Zero(freeCount);
  fit.priorErrors = Eigen::VectorXd::Zero(freeCount);
  for (Eigen::Index i = 0; i < freeCount; ++i) {
    const Eigen::Index coefficient =
        freeColumns[static_cast<std::size_t>(i)] - kCameraMatrixParameterCount;
    if (coefficient >= 0) {
      fit.priorSlopes[i] = std::sqrt(priorWeight);
      fit.priorErrors[i] = fit.priorSlopes[i] * coefficients[static_cast<std::size_t>(coefficient)];
    }
  }
  return fit;
}

Step dampedStep(const LinearFit& fit, const double damping) {
  const Eigen::Index freeCount = fit.priorSlopes.size();
  Eigen::Index rows = 2 * freeCount;  // the prior's and the damping's
  Eigen::VectorXd squaredLengths = fit.priorSlopes.array().square();
  for (const LinearView& view : fit.views) {
    rows += view.errors.size() + kPoseParameterCount;
    squaredLengths += view.intrinsics.colwise().squaredNorm().transpose();
  }

  // Each pose only moves its own picture's corners, so take away what moving the board could do
  // there. What's left has only the intrinsics in it. The last column is the errors.
  Eigen::MatrixXd left = Eigen::MatrixXd::Zero(rows, freeCount + 1);
  Eigen::Index row = 0;
  for (const LinearView& view : fit.views) {
    const Eigen::Index corners = view.errors.size();
    Eigen::MatrixXd columns = Eigen::MatrixXd::Zero(corners + kPoseParameterCount, freeCount + 1);
    columns.topRows(corners) << view.intrinsics, view.errors;
    left.middleRows(row, columns.rows()) = remainder(columns, dampedPose(view, damping));
    row += columns.rows();
  }
  left.block(row, 0, freeCount, freeCount).diagonal() = fit.priorSlopes;
  left.block(row, freeCount, freeCount, 1) = fit.priorErrors;
  row += freeCount;
  left.block(row, 0, freeCount, freeCount).diagonal() = (damping * squaredLengths).cwiseSqrt();

  const Eigen::VectorXd freeStep = leastSquares(left.leftCols(freeCount), -left.col(freeCount));

  Step step;
  step.intrinsics = Eigen::VectorXd::Zero(fit.intrinsicCount);
  step.intrinsics(fit.freeColumns) = freeStep;
  // With the intrinsics' step known, each picture gives its own pose's.
  for (const LinearView& view : fit.views) {
    Eigen::VectorXd target = Eigen::VectorXd::Zero(view.errors.size() + kPoseParameterCount);
    target.head(view.errors.size()) = -(view.errors + view.intrinsics * freeStep);
    step.poses.emplace_back(leastSquares(dampedPose(view, damping), target));
  }
  return step;
}

}  // namespace gompeicv::lens
