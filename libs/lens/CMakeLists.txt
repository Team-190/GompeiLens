cmake_minimum_required(VERSION 3.28)

include(../../cmake/Version.cmake)
project(
  gompeicv_lens
  VERSION ${GOMPEICV_VERSION}
  DESCRIPTION "Camera capture, lens models and guided intrinsic calibration"
  LANGUAGES CXX
)
include(../../cmake/GompeiCV.cmake)

gompeicv_need(eigen)
gompeicv_need(opencv)

add_library(
  gompeicv_lens
  src/lens.cpp
  src/lens_model.cpp
  src/opencv/opencv.cpp
  src/solver/check_input.cpp
  src/solver/cost.cpp
  src/solver/damped_step.cpp
  src/solver/degenerate.cpp
  src/solver/fit.cpp
  src/solver/opencv_solver.cpp
  src/uncertainty/remainder.cpp
  src/uncertainty/uncertainty.cpp
  src/uncertainty/view_information.cpp
  src/version.cpp
)
add_library(gompeicv::lens ALIAS gompeicv_lens)
target_include_directories(gompeicv_lens PUBLIC include PRIVATE src)
target_compile_definitions(gompeicv_lens PRIVATE GOMPEICV_VERSION="${PROJECT_VERSION}")
target_link_libraries(gompeicv_lens PUBLIC Eigen3::Eigen opencv::core PRIVATE opencv::calib3d)
set_target_properties(gompeicv_lens PROPERTIES POSITION_INDEPENDENT_CODE ON)
gompeicv_target_defaults(gompeicv_lens)

gompeicv_declare_license(gompeicv::lens SPDX BSD-3-Clause FILES ../../LICENSE)

if(GOMPEICV_TESTS)
  add_executable(
    gompeicv_lens_tests
    tests/jacobian_test.cpp
    tests/lens_test.cpp
    tests/projection_test.cpp
    tests/unprojection_test.cpp
    tests/solver/cost_test.cpp
    tests/solver/damped_step_test.cpp
    tests/solver/fit_test.cpp
    tests/solver/solver_test.cpp
    tests/support/board_corners.cpp
    tests/support/board_corners_test.cpp
    tests/uncertainty/uncertainty_test.cpp
    tests/version_test.cpp
  )
  target_include_directories(gompeicv_lens_tests PRIVATE src tests)
  target_link_libraries(gompeicv_lens_tests PRIVATE gompeicv::lens GTest::gtest_main)
  target_compile_definitions(gompeicv_lens_tests PRIVATE GOMPEICV_VERSION="${PROJECT_VERSION}")
  if(COMMAND gompeicv_copy_opencv_libs)
    gompeicv_copy_opencv_libs(gompeicv_lens_tests)
  endif()
  gompeicv_target_defaults(gompeicv_lens_tests)
  gtest_discover_tests(gompeicv_lens_tests DISCOVERY_MODE PRE_TEST)
endif()
