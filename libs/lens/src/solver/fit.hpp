#pragma once
#include "damped_step.hpp"
#include "gompeicv/lens/solver/solver.hpp"

namespace gompeicv::lens {
// The solution with the step added. A rotation that ends up longer than half a turn is replaced
// with the same rotation the other way round, because rotation vectors stop working at a full one.
SolverSolution applyStep(const SolverSolution& solution, const Step& step);

}  // namespace gompeicv::lens
