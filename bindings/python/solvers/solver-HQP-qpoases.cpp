// Copyright (c) 2025 CNRS

#include "tsid/bindings/python/solvers/expose-solvers.hpp"
#include "tsid/bindings/python/solvers/solver-HQP-qpoases.hpp"

#ifdef QPOASES_FOUND

namespace tsid {
namespace python {
void exposeSolverHQPqpoases() {
  SolverHQPQpoasesPythonVisitor<tsid::solvers::Solver_HQP_qpoases>::expose(
      "SolverHQP_qpoases");
}
}  // namespace python
}  // namespace tsid

#endif  // QPOASES_FOUND
