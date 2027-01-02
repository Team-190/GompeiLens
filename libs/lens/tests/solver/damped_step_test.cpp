#include "../../src/solver/damped_step.hpp"

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/QR>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "gompeicv/lens/intrinsics.hpp"
#include "gompeicv/lens/lens.hpp"
#include "gompeicv/lens/lens_model.hpp"
#include "gompeicv/lens/solver/solver.hpp"
#include "solver/cost.hpp"
#include "solver/fit.hpp"
#include "support/board_corners.hpp"
#include "uncertainty/remainder.hpp"
#include "uncertainty/view_information.hpp"

namespace gompeicv::lens {
namespace {

constexpr ImageSize kSize{.width = 1280, .height = 800};

// Noisy pictures, and a camera and poses that are a little off.
struct Scene {
  std::string name;
  LensModel model = LensModel::Radial2;
  SolverInput input;
  SolverSolution start;
};

Scene sceneOf(const std::string& name, const LensModel model, const Intrinsics& camera) {
  Scene scene{.name = name, .model = model, .input = {}, .start = {}};
  scene.start.intrinsics = camera;
  scene.start.poses = tiltedPoses(camera, kSize);
  scene.start.poses.resize(5);
  scene.input.views = viewsOf(camera, scene.start.poses, kSize);
  addNoise(scene.input.views, 0.1, 1);
  scene.start.intrinsics.fx += 8.0;
  scene.start.intrinsics.cy -= 5.0;
  for (BoardPose& pose : scene.start.poses) {
    pose.rotation.x() += 0.01;
    pose.translation.z() += 0.004;
  }
  return scene;
}

std::vector<Scene> scenes() {
  const auto with = [](const auto& distortion) {
    return Intrinsics{.fx = 800.0, .fy = 820.0, .cx = 650.0, .cy = 390.0, .distortion = distortion};
  };
  return {sceneOf("Radial3Tangential", LensModel::Radial3Tangential,
                  with(OpenCVDistortion{
                      .k1 = -0.1, .k2 = 0.03, .p1 = 0.002, .p2 = -0.003, .k3 = -0.01})),
          sceneOf("Fisheye", LensModel::Fisheye,
                  with(FisheyeDistortion{.k1 = 0.03, .k2 = -0.01, .k3 = 0.004, .k4 = -0.001}))};
}

// Every parameter the lens model has.
std::vector<Eigen::Index> freeColumnsOf(const LensModel model) {
  std::vector<Eigen::Index> columns(4 + static_cast<std::size_t>(coefficientCount(model)));
  std::iota(columns.begin(), columns.end(), 0);
  return columns;
}

std::vector<double> coefficientsOf(const Intrinsics& intrinsics) {
  return std::visit([](const auto& distortion) { return distortion.distortionCoefficients(); },
                    intrinsics.distortion);
}

LinearFit fitOf(const Scene& scene, const std::vector<Eigen::Index>& freeColumns,
                const double priorWeight) {
  const auto fit = linearize(scene.input, scene.start, freeColumns, priorWeight);
  if (!fit.has_value()) {
    ADD_FAILURE() << "no fit";
    return {};
  }
  return *fit;
}

Step stepOf(const Scene& scene, const std::vector<Eigen::Index>& freeColumns,
            const double priorWeight, const double damping) {
  return dampedStep(fitOf(scene, freeColumns, priorWeight), damping);
}

// The same step the slow way: every parameter in one big matrix, without taking the poses out.
Eigen::VectorXd wholeStep(const Scene& scene, const std::vector<Eigen::Index>& freeColumns,
                          const double priorWeight, const double damping) {
  const auto freeCount = static_cast<Eigen::Index>(freeColumns.size());
  const Eigen::Index unknowns = freeCount + 6 * static_cast<Eigen::Index>(scene.input.views.size());
  Eigen::Index numbers = 0;
  for (const BoardView& view : scene.input.views) {
    numbers += 2 * static_cast<Eigen::Index>(view.points.size());
  }

  Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(numbers + freeCount + unknowns, unknowns);
  Eigen::VectorXd errors = Eigen::VectorXd::Zero(matrix.rows());
  Eigen::Index row = 0;
  for (std::size_t i = 0; i < scene.input.views.size(); ++i) {
    const BoardView& view = scene.input.views[i];
    const auto [pixels, jacobian] =
        projectWithJacobian(scene.start.intrinsics, scene.start.poses[i], view.points);
    for (Eigen::Index column = 0; column < freeCount; ++column) {
      matrix.block(row, column, jacobian.rows(), 1) =
          jacobian.col(freeColumns[static_cast<std::size_t>(column)]);
    }
    matrix.block(row, freeCount + 6 * static_cast<Eigen::Index>(i), jacobian.rows(), 6) =
        jacobian.rightCols(6);
    for (std::size_t corner = 0; corner < pixels.size(); ++corner) {
      errors.segment<2>(row) =
          pixels[corner].value_or(Eigen::Vector2d::Zero()) - view.pixels[corner];
      row += 2;
    }
  }
  const std::vector<double> coefficients = coefficientsOf(scene.start.intrinsics);
  for (Eigen::Index i = 0; i < freeCount; ++i) {
    const Eigen::Index column = freeColumns[static_cast<std::size_t>(i)];
    if (column >= 4) {
      matrix(row + i, i) = std::sqrt(priorWeight);
      errors[row + i] = std::sqrt(priorWeight) * coefficients[static_cast<std::size_t>(column - 4)];
    }
  }
  row += freeCount;
  const Eigen::VectorXd lengths = matrix.colwise().norm();
  matrix.bottomRows(unknowns).diagonal() = std::sqrt(damping) * lengths;

  const Eigen::MatrixXd scaled = matrix * lengths.cwiseInverse().asDiagonal();
  const Eigen::VectorXd solution = scaled.colPivHouseholderQr().solve(-errors);
  return solution.cwiseQuotient(lengths);
}

TEST(DampedStep, MatchesSolvingTheWholeProblemAtOnce) {
  for (const Scene& scene : scenes()) {
    const std::vector<Eigen::Index> freeColumns = freeColumnsOf(scene.model);
    const auto freeCount = static_cast<Eigen::Index>(freeColumns.size());
    for (const double damping : {0.0, 1e-3, 1.0}) {
      SCOPED_TRACE(scene.name + " with damping " + std::to_string(damping));
      const Eigen::VectorXd want = wholeStep(scene, freeColumns, 0.5, damping);

      const Step step = stepOf(scene, freeColumns, 0.5, damping);

      EXPECT_TRUE(step.intrinsics.head(freeCount).isApprox(want.head(freeCount), 1e-7));
      ASSERT_EQ(step.poses.size(), scene.input.views.size());
      for (std::size_t i = 0; i < step.poses.size(); ++i) {
        const Eigen::VectorXd pose = want.segment(freeCount + 6 * static_cast<Eigen::Index>(i), 6);
        EXPECT_TRUE(step.poses[i].isApprox(pose, 1e-7)) << i;
      }
    }
  }
}

// So the uncertainty describes the same fit. At the best step, the information times the step
// is the downhill direction.
TEST(DampedStep, UndampedMatchesTheInformationInThePictures) {
  for (const Scene& scene : scenes()) {
    SCOPED_TRACE(scene.name);
    const std::vector<Eigen::Index> freeColumns = freeColumnsOf(scene.model);
    const auto freeCount = static_cast<Eigen::Index>(freeColumns.size());
    Eigen::MatrixXd information = Eigen::MatrixXd::Zero(freeCount, freeCount);
    Eigen::VectorXd downhill = Eigen::VectorXd::Zero(freeCount);
    const LinearFit fit = fitOf(scene, freeColumns, 0.0);
    ASSERT_EQ(fit.views.size(), scene.input.views.size());
    for (std::size_t i = 0; i < scene.input.views.size(); ++i) {
      information += viewInformation(scene.start.intrinsics, scene.start.poses[i],
                                     scene.input.views[i].points, scene.model, 1.0);
      const LinearView& view = fit.views[i];
      downhill -= remainder(view.intrinsics, view.pose).transpose() * view.errors;
    }

    const Step step = dampedStep(fit, 0.0);

    // Divided by each parameter's size, or the focal lengths would hide the coefficients.
    const Eigen::VectorXd sizes = information.diagonal().cwiseSqrt();
    const Eigen::VectorXd got = information * step.intrinsics.head(freeCount);
    EXPECT_TRUE(got.cwiseQuotient(sizes).isApprox(downhill.cwiseQuotient(sizes), 1e-6));
  }
}

TEST(DampedStep, LeavesLockedIntrinsicsAlone) {
  for (const Scene& scene : scenes()) {
    SCOPED_TRACE(scene.name);
    // Not next to each other, so that mixing up which is which shows.
    const Step step = stepOf(scene, {0, 2, 5}, 0.5, 1e-3);

    ASSERT_EQ(step.intrinsics.size(), intrinsicCount(scene.start.intrinsics));
    for (Eigen::Index i = 0; i < step.intrinsics.size(); ++i) {
      if (i == 0 || i == 2 || i == 5) {
        EXPECT_NE(step.intrinsics[i], 0.0) << i;
      } else {
        EXPECT_EQ(step.intrinsics[i], 0.0) << i;
      }
    }
    const Eigen::VectorXd want = wholeStep(scene, {0, 2, 5}, 0.5, 1e-3);
    EXPECT_NEAR(step.intrinsics[5] / want[2], 1.0, 1e-7);
  }
}

TEST(DampedStep, TakesMostOfTheErrorAway) {
  for (const Scene& scene : scenes()) {
    SCOPED_TRACE(scene.name);
    const Step step = stepOf(scene, freeColumnsOf(scene.model), 0.0, 0.0);
    EXPECT_LT(cost(scene.input, applyStep(scene.start, step), 0.0),
              0.05 * cost(scene.input, scene.start, 0.0));
  }
}

TEST(DampedStep, IsShorterWithMoreDamping) {
  for (const Scene& scene : scenes()) {
    SCOPED_TRACE(scene.name);
    const std::vector<Eigen::Index> freeColumns = freeColumnsOf(scene.model);
    const double whole = std::abs(stepOf(scene, freeColumns, 0.0, 0.0).intrinsics[0]);
    const double damped = std::abs(stepOf(scene, freeColumns, 0.0, 1e6).intrinsics[0]);
    EXPECT_LT(damped, 1e-3 * whole);
  }
}

TEST(DampedStep, AStrongPriorTakesTheCoefficientsToZero) {
  for (const Scene& scene : scenes()) {
    SCOPED_TRACE(scene.name);
    const Step step = stepOf(scene, freeColumnsOf(scene.model), 1e14, 0.0);
    const std::vector<double> coefficients = coefficientsOf(scene.start.intrinsics);
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
      EXPECT_NEAR(coefficients[i] + step.intrinsics[4 + static_cast<Eigen::Index>(i)], 0.0, 1e-6)
          << i;
    }
  }
}

// With no distortion, k1 and k4 do exactly opposite things.
TEST(DampedStep, IsFiniteWhenParametersCantBeToldApart) {
  Scene scene = scenes().front();
  scene.start.intrinsics.distortion = OpenCVDistortion{};
  for (const double damping : {0.0, 1e-3}) {
    SCOPED_TRACE(damping);
    const Step step = stepOf(scene, freeColumnsOf(LensModel::Full), 0.0, damping);
    EXPECT_TRUE(step.intrinsics.allFinite());
    for (const auto& pose : step.poses) {
      EXPECT_TRUE(pose.allFinite());
    }
  }
}

TEST(Linearize, GivesNothingIfACornerIsBehindTheCamera) {
  Scene scene = scenes().front();
  scene.start.poses[3].translation.z() = -1.0;
  EXPECT_FALSE(linearize(scene.input, scene.start, {0, 1}, 0.0).has_value());
}

}  // namespace
}  // namespace gompeicv::lens
