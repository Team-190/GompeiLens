#include "solver/fit.hpp"

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cstddef>
#include <numbers>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "gompeicv/lens/intrinsics.hpp"
#include "gompeicv/lens/lens.hpp"
#include "gompeicv/lens/solver/solver.hpp"
#include "support/board_corners.hpp"

namespace gompeicv::lens {
namespace {

struct Camera {
  std::string name;
  Intrinsics intrinsics;
};

std::vector<Camera> cameras() {
  const auto with = [](const auto& distortion) {
    return Intrinsics{.fx = 800.0, .fy = 820.0, .cx = 650.0, .cy = 390.0, .distortion = distortion};
  };
  return {{"OpenCV", with(OpenCVDistortion{.k1 = -0.1, .k2 = 0.03, .p1 = 0.002, .tauY = 0.01})},
          {"Fisheye", with(FisheyeDistortion{.k1 = 0.03, .k2 = -0.01, .k3 = 0.004, .k4 = -0.001})}};
}

// The camera, with a board half a metre away, turned by each rotation.
SolverSolution solutionOf(const Intrinsics& intrinsics,
                          const std::vector<Eigen::Vector3d>& rotations) {
  SolverSolution solution{.intrinsics = intrinsics, .poses = {}};
  for (const Eigen::Vector3d& rotation : rotations) {
    solution.poses.push_back({.rotation = rotation, .translation = {0.01, -0.02, 0.5}});
  }
  return solution;
}

Step zeroStepFor(const SolverSolution& solution) {
  return {.intrinsics = Eigen::VectorXd::Zero(intrinsicCount(solution.intrinsics)),
          .poses = std::vector<Eigen::Vector<double, 6>>(solution.poses.size(),
                                                         Eigen::Vector<double, 6>::Zero())};
}

// In the Jacobian's order.
std::vector<double> numbersOf(const Intrinsics& intrinsics) {
  std::vector<double> numbers{intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy};
  const std::vector<double> coefficients =
      std::visit([](const auto& distortion) { return distortion.distortionCoefficients(); },
                 intrinsics.distortion);
  numbers.insert(numbers.end(), coefficients.begin(), coefficients.end());
  return numbers;
}

TEST(ApplyStep, AZeroStepChangesNothing) {
  for (const auto& [name, intrinsics] : cameras()) {
    SCOPED_TRACE(name);
    const SolverSolution solution = solutionOf(intrinsics, {{0.1, 0.2, 0.3}, {-0.3, 0.0, 3.0}});
    const SolverSolution next = applyStep(solution, zeroStepFor(solution));
    EXPECT_EQ(next.intrinsics, solution.intrinsics);
    ASSERT_EQ(next.poses.size(), solution.poses.size());
    for (std::size_t i = 0; i < next.poses.size(); ++i) {
      EXPECT_EQ(next.poses[i].rotation, solution.poses[i].rotation) << i;
      EXPECT_EQ(next.poses[i].translation, solution.poses[i].translation) << i;
    }
  }
}

TEST(ApplyStep, AddsEachNumberToItsOwnParameter) {
  for (const auto& [name, intrinsics] : cameras()) {
    SCOPED_TRACE(name);
    const SolverSolution solution = solutionOf(intrinsics, {{0.1, 0.2, 0.3}, {-0.3, 0.0, 1.0}});
    // Every number is different, so a mix-up shows.
    Step step = zeroStepFor(solution);
    for (Eigen::Index i = 0; i < step.intrinsics.size(); ++i) {
      step.intrinsics[i] = 0.001 * static_cast<double>(i + 1);
    }
    step.poses[0] << 0.01, 0.02, 0.03, 0.04, 0.05, 0.06;
    step.poses[1] << -0.07, -0.08, -0.09, -0.10, -0.11, -0.12;

    const SolverSolution next = applyStep(solution, step);

    const std::vector<double> before = numbersOf(solution.intrinsics);
    const std::vector<double> after = numbersOf(next.intrinsics);
    ASSERT_EQ(after.size(), before.size());
    for (std::size_t i = 0; i < after.size(); ++i) {
      EXPECT_NEAR(after[i] - before[i], step.intrinsics[static_cast<Eigen::Index>(i)], 1e-12) << i;
    }
    for (std::size_t i = 0; i < next.poses.size(); ++i) {
      const Eigen::Vector3d turned = next.poses[i].rotation - solution.poses[i].rotation;
      const Eigen::Vector3d shifted = next.poses[i].translation - solution.poses[i].translation;
      EXPECT_TRUE(turned.isApprox(step.poses[i].head<3>(), 1e-12)) << i;
      EXPECT_TRUE(shifted.isApprox(step.poses[i].tail<3>(), 1e-12)) << i;
    }
  }
}

TEST(ApplyStep, TurnsLongRotationsTheOtherWayRound) {
  const std::vector<Eigen::Vector3d> corners = boardCorners();
  for (const auto& [name, intrinsics] : cameras()) {
    SCOPED_TRACE(name);
    const SolverSolution solution = solutionOf(intrinsics, {{0.2, 0.1, 3.1}, {0.2, 0.1, -3.1}});
    Step step = zeroStepFor(solution);
    step.poses[0][2] = 0.2;
    step.poses[1][2] = -0.2;

    const SolverSolution next = applyStep(solution, step);

    for (std::size_t i = 0; i < next.poses.size(); ++i) {
      SCOPED_TRACE(i);
      BoardPose unwrapped = solution.poses[i];
      unwrapped.rotation += step.poses[i].head<3>();
      ASSERT_GT(unwrapped.rotation.norm(), std::numbers::pi);
      EXPECT_LT(next.poses[i].rotation.norm(), std::numbers::pi);

      // It's still the same rotation, so no corner moves.
      const auto expected = project(intrinsics, unwrapped, corners);
      const auto pixels = project(intrinsics, next.poses[i], corners);
      for (std::size_t corner = 0; corner < corners.size(); ++corner) {
        ASSERT_TRUE(expected[corner].has_value() && pixels[corner].has_value()) << corner;
        const Eigen::Vector2d moved = pixels[corner].value_or(Eigen::Vector2d::Zero()) -
                                      expected[corner].value_or(Eigen::Vector2d::Zero());
        EXPECT_LT(moved.norm(), 1e-9) << corner;
      }
    }
  }
}

}  // namespace
}  // namespace gompeicv::lens
