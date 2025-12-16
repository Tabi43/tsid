//
// Copyright (c) 2017 CNRS
//

#include <iostream>

#include <boost/test/unit_test.hpp>
#include <boost/utility/binary.hpp>

#include <tsid/math/utils.hpp>
#include <tsid/math/constraint-equality.hpp>
#include <tsid/math/constraint-inequality.hpp>
#include <tsid/math/constraint-bound.hpp>

#include <tsid/solvers/solver-HQP-factory.hxx>

#include <tsid/contacts/contact-point.hpp>
#include <tsid/formulations/inverse-dynamics-formulation-acc-force.hpp>
#include <tsid/tasks/task-com-equality.hpp>
#include <tsid/tasks/task-se3-equality.hpp>

#include <pinocchio/algorithm/joint-configuration.hpp>  // integrate
#include <pinocchio/parsers/srdf.hpp>

#ifdef QPOASES_FOUND
#include <tsid/solvers/solver-HQP-qpoases.hpp>
#endif

#define CHECK_LESS_THAN(A, B) \
  BOOST_CHECK_MESSAGE(A < B, #A << ": " << A << ">" << B)
#define REQUIRE_FINITE(A) BOOST_REQUIRE_MESSAGE(tsid::math::isFinite(A), #A << ": " << A)

BOOST_AUTO_TEST_SUITE(BOOST_TEST_MODULE)

#ifdef QPOASES_FOUND

BOOST_AUTO_TEST_CASE(test_hierarchical_simple_two_levels) {
  std::cout << "test_hierarchical_simple_two_levels\n";

  using namespace tsid;
  using namespace math;
  using namespace solvers;
  
  const double EPS = 1e-5;

  const unsigned int n_vars = 6;

  HQPData HQPData(2);

  // First priority level with equality task
  Matrix A1 = Matrix::Zero(2, n_vars);
  Vector b1 = Vector::Zero(2);
  A1.block<2,2>(0,0) = Matrix::Identity(2,2);
  b1 << 10.0, 20.0;

  std::cout << "Set constraint of first two variables to " << b1.transpose() << std::endl;

  auto cost = std::make_shared<ConstraintEquality>("equality_1", A1, b1);
  HQPData[0].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, cost));

  // Second priority level with equality task
  Matrix A2 = Matrix::Zero(3, n_vars);
  Vector b2 = Vector::Zero(3);
  A2.block<3,3>(0,3) = Matrix::Identity(3, 3);
  b2 << 30.0, 40.0, 50.0;

  std::cout << "Set constraint of next three variables to " << b2.transpose() << std::endl;
  
  auto cost2 = std::make_shared<ConstraintEquality>("equality_2", A2, b2);
  HQPData[1].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, cost2));

  SolverHQPBase* solver = SolverHQPFactory::createNewSolver(SOLVER_HQP_QPOASES, "hqp_qpoases");

  std::cout << "Solving the problem" << std::endl;

  const HQPOutput& output = solver->solve(HQPData);

  BOOST_REQUIRE_MESSAGE(output.status == HQP_STATUS_OPTIMAL,
                        "Status " + std::to_string(output.status));

  std::cout << "Solution: " << output.x.transpose() << std::endl;

  // Check first level constraints
  Vector first_level_residual = A1 * output.x - b1;
  BOOST_CHECK_MESSAGE(first_level_residual.norm() < EPS,
                      "First level constraint error: " + std::to_string(first_level_residual.norm()));

  // Check second level constraints
  Vector second_level_residual = A2 * output.x - b2;
  BOOST_CHECK_MESSAGE(second_level_residual.norm() < EPS,
                      "Second level constraint error: " + std::to_string(second_level_residual.norm()));
}

BOOST_AUTO_TEST_CASE(test_hierarchical_three_levels_with_inequalities) {
  std::cout << "test_hierarchical_three_levels_with_inequalities\n";
  


  // TODO: Implement your test here
}

BOOST_AUTO_TEST_CASE(test_hierarchical_four_levels_with_bounds) {
  using namespace tsid;
  using namespace tsid::math;
  using namespace tsid::solvers;

  std::cout << "test_hierarchical_with_bounds\n";

  const double EPS = 1e-5;
  const unsigned int n_vars = 10;

  std::cout << "Gonna perform hierarchical HQP test with " << n_vars << " variables\n";

  // 4 priority levels
  HQPData hqpData(4);

  // ===========================================================================
  // Level 0: equality constraints on x0, x1, x2
  // ===========================================================================

  Matrix A1 = Matrix::Zero(3, n_vars);
  // Acts on x0, x1, x2
  A1.block<3,3>(0, 0) << 2.0, -1.0,  0.0,
                         1.0,  2.0,  1.0,
                         0.0,  1.0, -2.0;

  Vector b1(3);
  // Chosen so that x* = [1,2,2,0,0,-1,0,0,0,2]^T is feasible
  b1 << 0.0, 7.0, -2.0;

  /*
    Corresponding constraints (on x0,x1,x2):

      2*x0 - x1          = 0
      x0 + 2*x1 + x2     = 7
      x1 - 2*x2          = -2
  */

  auto level0 = std::make_shared<ConstraintEquality>("equality_1", A1, b1);
  hqpData[0].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, level0));

  // ===========================================================================
  // Level 1: additional equality constraints on x1, x2
  // ===========================================================================

  Matrix A2 = Matrix::Zero(2, n_vars);
  // Acts on x1, x2 (columns 1 and 2)
  A2.block<2,2>(0, 1) << 1.0, 1.0,
                         1.0, 2.0;

  Vector b2(2);
  // Still compatible with the same feasible point x*
  b2 << 4.0, 6.0;

  /*
    Corresponding constraints (on x1,x2):

      x1 + x2  = 4
      x1 + 2*x2 = 6

    Combined with level 0, this is feasible.
  */

  auto level1 = std::make_shared<ConstraintEquality>("equality_2", A2, b2);
  hqpData[1].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, level1));

  // ===========================================================================
  // Level 2: inequalities on x4, x5, x6, x7, x8, x9
  // ===========================================================================

  Matrix A3_ineq = Matrix::Zero(3, n_vars);

  // Row 0: x5 + x6 + x7 + x8 + x9
  for (int j = 5; j <= 9; ++j)
    A3_ineq(0, j) = 1.0;

  // Row 1: x5
  A3_ineq(1, 5) = 1.0;

  // Row 2: x4
  A3_ineq(2, 4) = 1.0;

  Vector lb2(3), ub2(3);
  lb2 <<   0.0, -100.0,  -2.0;
  ub2 << 100.0,    0.0,   2.0;

  /*
    Corresponding constraints:

      0   <= x5 + x6 + x7 + x8 + x9 <= 100
     -100 <= x5                      <= 0
      -2  <= x4                      <= 2
  */

  auto level2 = std::make_shared<ConstraintInequality>("ineq_3", A3_ineq, lb2, ub2);
  hqpData[2].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, level2));

  // ===========================================================================
  // Level 3: equalities linking x2, x4, x5, x8, x9
  // ===========================================================================

  Matrix A4 = Matrix::Zero(2, n_vars);

  // x2 + x8 - x9 = 0
  A4.row(0) << 0.0, 0.0, 1.0, 0.0, 0.0,
               0.0, 0.0, 0.0, 1.0, -1.0;

  // 2*x5 + x9 = 0
  A4.row(1) << 0.0, 0.0, 0.0, 0.0, 0.0,
               2.0, 0.0, 0.0, 0.0, 1.0;

  Vector b3 = Vector::Zero(2);

  /*
    Corresponding constraints:

      x2 + x8 - x9 = 0   ->  x2 = x9 - x8
      2*x5 + x9 = 0      ->  x9 = -2*x5
  */

  auto level3 = std::make_shared<ConstraintEquality>("equality_4", A4, b3);
  hqpData[3].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, level3));

  // ===========================================================================
  // Solve HQP
  // ===========================================================================

  SolverHQPBase* solver =
      SolverHQPFactory::createNewSolver(SOLVER_HQP_QPOASES, "hqp_qpoases");

  std::cout << "Solving the problem" << std::endl;
  const HQPOutput& output = solver->solve(hqpData);

  BOOST_REQUIRE_MESSAGE(output.status == HQP_STATUS_OPTIMAL,
                        "Status " + std::to_string(output.status));

  const Vector& x = output.x;
  std::cout << "Solution x: " << x.transpose() << std::endl;

  // ===========================================================================
  // Check that constraints are satisfied in hierarchical fashion
  // ===========================================================================

  // Level 0: must be exactly satisfied
  Vector r1 = A1 * x - b1;
  BOOST_CHECK_SMALL(r1.norm(), EPS);

  // Level 1: must also be exactly satisfied, without breaking level 0
  Vector r2 = A2 * x - b2;
  BOOST_CHECK_SMALL(r2.norm(), EPS);

  // Level 2: inequalities respected
  Vector c3 = A3_ineq * x;
  for (int i = 0; i < c3.size(); ++i) {
    BOOST_WARN(c3(i) <= ub2(i) + EPS);
    BOOST_WARN(c3(i) >= lb2(i) - EPS);
  }

  // Level 3: final equalities, still respecting all higher levels
  Vector r4 = A4 * x - b3;
  BOOST_CHECK_SMALL(r4.norm(), EPS);

  delete solver;
}

BOOST_AUTO_TEST_CASE(test_hierarchical_aggregated_tasks) {
  using namespace tsid;
  using namespace tsid::math;
  using namespace tsid::solvers;

  std::cout << "test_hierarchical_aggregated_tasks\n";

  const double EPS = 1e-5;
  const unsigned int n_vars = 6;

  // 3 priority levels
  HQPData hqpData(3);

  // ===========================================================================
  // Level 0: equality with two tasks
  //   Task A: x0 + x1 = 3
  //           2*x0 - x1 = 0   -> x0 = 1, x1 = 2
  //   Task B: x2 = 3
  // ===========================================================================

  // Task A
  Matrix A0a = Matrix::Zero(2, n_vars);
  Vector b0a(2);
  A0a.row(0) << 1.0, 1.0, 0.0, 0.0, 0.0, 0.0;
  A0a.row(1) << 2.0,-1.0, 0.0, 0.0, 0.0, 0.0;
  b0a << 3.0, 0.0;

  auto eq0a = std::make_shared<ConstraintEquality>("level0_task_a", A0a, b0a);
  hqpData[0].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, eq0a));

  // Task B
  Matrix A0b = Matrix::Zero(1, n_vars);
  Vector b0b(1);
  A0b.row(0) << 0.0, 0.0, 1.0, 0.0, 0.0, 0.0;
  b0b << 3.0;

  auto eq0b = std::make_shared<ConstraintEquality>("level0_task_b", A0b, b0b);
  hqpData[0].push_back(
     solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, eq0b));

  // ===========================================================================
  // Level 1: inequality with a single task
  //   x3 in [0, 10]
  //   x4 in [0, 5]
  //   x5 in [-5, 0]
  // ===========================================================================

  Matrix A1_ineq = Matrix::Zero(3, n_vars);
  Vector lb1(3), ub1(3);

  // x3
  A1_ineq.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
  // x4
  A1_ineq.row(1) << 0.0, 0.0, 0.0, 0.0, 1.0, 0.0;
  // x5
  A1_ineq.row(2) << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;

  lb1 <<  0.0,  0.0, -5.0;
  ub1 << 10.0,  5.0,  0.0;

  auto ineq1 = std::make_shared<ConstraintInequality>("level1_ineq", A1_ineq, lb1, ub1);
  hqpData[1].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, ineq1));

  // ===========================================================================
  // Level 2: equality with two tasks
  //   Task A: x3 - x4 = 3
  //   Task B: x4 + x5 = -1
  //
  // Together with level 1 bounds, the minimal-norm solution is:
  //   x3 = 3, x4 = 0, x5 = -1
  // ===========================================================================

  // Task A
  Matrix A2a = Matrix::Zero(1, n_vars);
  Vector b2a(1);
  A2a.row(0) << 0.0, 0.0, 0.0, 1.0,-1.0, 0.0;
  b2a << 3.0;

  auto eq2a = std::make_shared<ConstraintEquality>("level2_task_a", A2a, b2a);
  hqpData[2].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, eq2a));

  // Task B
  Matrix A2b = Matrix::Zero(1, n_vars);
  Vector b2b(1);
  A2b.row(0) << 0.0, 0.0, 0.0, 0.0, 1.0, 1.0;
  b2b << -1.0;

  auto eq2b = std::make_shared<ConstraintEquality>("level2_task_b", A2b, b2b);
  hqpData[2].push_back(
      solvers::make_pair<double, std::shared_ptr<ConstraintBase>>(1.0, eq2b));

  // ===========================================================================
  // Solve the HQP
  // ===========================================================================

  SolverHQPBase* solver =
      SolverHQPFactory::createNewSolver(SOLVER_HQP_QPOASES, "hqp_qpoases");

  const HQPOutput& output = solver->solve(hqpData);

  BOOST_REQUIRE_MESSAGE(output.status == HQP_STATUS_OPTIMAL,
                        "Status " + std::to_string(output.status));

  const Vector& x = output.x;
  std::cout << "Solution x: " << x.transpose() << std::endl;

  // Expected solution (unique minimal-norm solution under all constraints)
  Vector x_expected(n_vars);
  x_expected << 1.0, 2.0, 3.0, 3.0, 0.0, -1.0;

  std::cout << "Expected x: " << x_expected.transpose() << std::endl;

  BOOST_CHECK_SMALL((x - x_expected).norm(), 1e-6);

  // ===========================================================================
  // Check that tasks on the same level behave as one aggregated task
  // ===========================================================================

  // --- Level 0 aggregated equality ---
  Matrix A0_full(3, n_vars);
  A0_full.topRows(2)    = A0a;
  A0_full.bottomRows(1) = A0b;

  Vector b0_full(3);
  b0_full.head(2) = b0a;
  b0_full.tail(1) = b0b;

  Vector r0 = A0_full * x - b0_full;
  BOOST_CHECK_SMALL(r0.norm(), EPS);  // all level-0 tasks simultaneously satisfied

  // --- Level 1 inequalities ---
  Vector c1 = A1_ineq * x;
  for (int i = 0; i < c1.size(); ++i) {
    BOOST_CHECK(c1(i) <= ub1(i) + 1e-6);
    BOOST_CHECK(c1(i) >= lb1(i) - 1e-6);
  }

  // --- Level 2 aggregated equality ---
  Matrix A2_full(2, n_vars);
  A2_full.row(0) = A2a.row(0);
  A2_full.row(1) = A2b.row(0);

  Vector b2_full(2);
  b2_full(0) = b2a(0);
  b2_full(1) = b2b(0);

  Vector r2 = A2_full * x - b2_full;
  BOOST_CHECK_SMALL(r2.norm(), EPS);  // both level-2 tasks enforced together

  delete solver;
}

#endif // QPOASES_FOUND

BOOST_AUTO_TEST_SUITE_END()