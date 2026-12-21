# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

TSID (Task Space Inverse Dynamics) is a C++17 library for optimization-based
inverse-dynamics control of multi-body systems, built on top of
[Pinocchio](https://github.com/stack-of-tasks/pinocchio). It formulates whole-body
control as a sequence of Quadratic Programs (a Hierarchical QP, or HQP) and
solves it with a pluggable backend solver (eiquadprog by default; qpOASES,
qpmad, OSQP and ProxQP optionally). Python bindings (via Boost.Python +
EigenPy) expose the full API under the `tsid` module.

## Build

The repo vendors `jrl-cmakemodules` as the `cmake/` git submodule — make sure
it's initialized (`git submodule update --init`) before configuring.

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=RELEASE -DBUILD_TESTING=ON -DBUILD_PYTHON_INTERFACE=ON
make -j$(nproc)
```

Useful CMake options (all defined in the top-level `CMakeLists.txt`):
- `BUILD_PYTHON_INTERFACE` — build the `bindings/python` Boost.Python module.
- `BUILD_TESTING` — build the Boost.Test C++ suite and the python tests under `tests/`.
- `BUILD_WITH_PROXQP` / `BUILD_WITH_OSQP` — enable the optional ProxQP/OSQP solver backends (require `proxsuite`/`OsqpEigen`).
- `qpOASES` and `qpmad` are auto-detected via `find_package(... QUIET)`; if found, their solver backends and headers are compiled in automatically (no flag needed), guarded by `QPOASES_FOUND` / `TSID_QPMAD_FOUND` preprocessor defines.
- `INITIALIZE_WITH_NAN` — initialize Eigen entries with NaN (debug aid for uninitialized-value bugs).
- `EIGEN_RUNTIME_NO_MALLOC` (ON by default) — asserts if Eigen allocates at runtime in hot paths.

An existing build tree lives in `build/` configured with
`BUILD_TESTING=ON`, `BUILD_PYTHON_INTERFACE=ON`, `CMAKE_BUILD_TYPE=Debug`.

## Tests

C++ tests use Boost.Test and are registered with CTest via the
`add_testcase()` macro in `tests/CMakeLists.txt`.

```bash
cd build
ctest                       # run all tests
ctest -R hqp_solvers        # run a single test by name (matches tests/CMakeLists.txt add_testcase names)
./tests/hqp_solvers --run_test=<suite>/<case>   # run a single Boost.Test case directly
```

Test names map 1:1 to files in `tests/*.cpp` (e.g. `tasks.cpp`, `contacts.cpp`,
`tsid-formulation.cpp`, `hierarchical_qp.cpp`, `hqp_solvers.cpp`). Several tests
need `TSID_SOURCE_DIR` (set automatically by CMake) to locate test models under
`models/`.

Python tests live in `tests/python/test_*.py` and run against the built
bindings module (needs `BUILD_PYTHON_INTERFACE=ON` and the build's Python path,
e.g. `PYTHONPATH=build/bindings/python`). They're standard unittest-style
scripts, runnable directly: `python tests/python/test_Formulation.py`.

## Linting / formatting

Pre-commit hooks (`.pre-commit-config.yaml`) enforce:
- `ruff` + `ruff-format` for Python (config in `pyproject.toml`).
- `clang-format` for C++/headers, Google style with `SortIncludes: false` (run `pre-commit run clang-format --all-files` or `clang-format -i <file>`).
- `cmake-format` for `CMakeLists.txt` / `.cmake` files.
- `toml-sort` for `pyproject.toml`.

Run `pre-commit run --all-files` before sending a PR if pre-commit is installed.

## Architecture

The core abstraction is the **Hierarchical Quadratic Program (HQP)**: a list of
priority levels, where each level is a list of `(weight, constraint)` pairs
(`solvers::ConstraintLevel`, `solvers::HQPData` in `include/tsid/solvers/fwd.hpp`).
Level 0 constraints are solved first as hard constraints; lower-priority levels
are solved in the null-space of higher ones (or, if `m_hard_priority` is
disabled, blended via weighted least-squares within the same level). A QP
solver backend (`solvers::SolverHQPBase` subclasses) takes this `HQPData` and
returns an `HQPOutput`.

Data flow through the library, end to end:

1. **`robots::RobotWrapper`** (`src/robots/robot-wrapper.cpp`) wraps a Pinocchio
   `Model`/`Data` pair and exposes kinematics/dynamics queries (mass matrix,
   Jacobians, frame placements, etc.) used by everything downstream.
2. **`tasks::*`** (`src/tasks/`) — each task (CoM, SE3 frame, joint posture,
   actuation bounds, contact force, capture point, angular momentum, ...)
   implements `TaskBase::compute(t, q, v, data)` and returns a
   `math::ConstraintBase` (equality/inequality/bound) expressed in the
   robot's generalized coordinates. Tasks derive from one of the abstract
   roles in `tasks/task-motion.hpp`, `tasks/task-actuation.hpp`, or
   `tasks/task-contact-force.hpp` depending on what variable they constrain.
3. **`contacts::*`** (`src/contacts/`) wrap a motion task (typically SE3) plus
   a force task/constraint for a rigid contact point or 6D contact (e.g.
   `contact-point.hpp`, `contact-6d.hpp`), and add reaction forces as
   additional optimization variables.
4. **`formulations::InverseDynamicsFormulationAccForce`**
   (`src/formulations/inverse-dynamics-formulation-acc-force.cpp`) is the
   central orchestrator implementing `InverseDynamicsFormulationBase`. It owns
   the robot, the set of active tasks/contacts/measured-forces
   (`TaskLevel`/`TaskLevelForce`/`MeasuredForceLevel` structs in
   `formulations/inverse-dynamics-formulation-base.hpp`), and on each
   `computeProblemData(t, q, v)` call assembles all task constraints into an
   `HQPData` (one `ConstraintLevel` per declared priority, see
   `formulations/contact-level.hpp`). The optimization variable is
   `[joint accelerations; contact forces; actuator torques]`.
5. **`solvers::SolverHQP*`** (`src/solvers/`) consume the `HQPData` and produce
   an `HQPOutput` (accelerations, torques, contact forces, solver status).
   `solver-HQP-factory.hpp`/`.hxx` constructs the solver from the
   `solvers::SolverHQP` enum (`SOLVER_HQP_EIQUADPROG`,
   `SOLVER_HQP_EIQUADPROG_FAST`, `SOLVER_HQP_EIQUADPROG_RT`, and conditionally
   `SOLVER_HQP_QPMAD` / `SOLVER_HQP_PROXQP` / `SOLVER_HQP_OSQP` /
   `SOLVER_HQP_QPOASES` depending on which optional backends were compiled in).
   `solver-HQP-eiquadprog-rt.hpp/.hxx` is a fixed-size templated
   (`nVars`/`nEqCon`/`nIneqCon`) real-time variant for embedded use.
6. **`trajectories::*`** (`src/trajectories/`) generate reference
   pos/vel/acc samples (`trajectories::TrajectorySample`) fed into tasks as
   desired setpoints (e.g. `trajectory-se3.hpp` for Cartesian trajectories).

Python bindings in `bindings/python/` mirror this structure 1:1
(`bindings/python/tasks/`, `.../contacts/`, `.../formulations/`,
`.../solvers/`, `.../robots/`, `.../trajectories/`); each subdirectory has an
`expose-*.hpp`/`.cpp` that registers the corresponding C++ classes with
Boost.Python. `include/tsid/bindings/python/` holds the matching headers.
When adding a new task/contact/solver in C++, the equivalent binding usually
needs to be added in the matching `bindings/python/<category>/` file and
registered in that category's `expose-*.cpp`.

`exercizes/` and `demo/` are example/teaching scripts (manipulator, biped,
quadruped control) built on the Python API — useful as worked examples of how
the formulation/task/solver pieces are wired together in practice, not part
of the library itself.

## Notable conventions

- `EIGEN_MAKE_ALIGNED_OPERATOR_NEW` is added to nearly every public class
  because TSID is built with fixed-size Eigen members; keep this when adding
  new classes with Eigen matrix/vector members.
- `EIGEN_RUNTIME_NO_MALLOC` is on by default — avoid introducing dynamic
  Eigen allocations inside `compute()`/`solve()` hot paths; preallocate in
  constructors/`resize()` instead.
- Several headers/macros use the `TSID_DEPRECATED` / `tsid/deprecated.hh`
  pattern for phased API renames (see `pos`/`vel`/`acc` renaming in
  `trajectory-base.hpp`, called out in the top-level `CMakeLists.txt` as the
  reason `-Wno-deprecated-declarations` is currently set).
- Optional solver backends are conditionally compiled in via
  `QPOASES_FOUND`, `TSID_QPMAD_FOUND`, `TSID_WITH_PROXSUITE`, `TSID_WITH_OSQP`
  preprocessor defines — guard any backend-specific code with the matching
  `#ifdef`.
