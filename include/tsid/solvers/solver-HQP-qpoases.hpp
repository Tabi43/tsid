//
// Copyright (c) 2017 CNRS
//
#ifndef __invdyn_solvers_hqp_qpoases_hpp__
#define __invdyn_solvers_hqp_qpoases_hpp__

#ifdef QPOASES_FOUND

#include <tsid/solvers/solver-HQP-base.hpp>
#include <qpOASES.hpp>
#include <vector>

namespace tsid {
namespace solvers {

typedef math::Matrix Matrix;
typedef math::Vector Vector;
typedef math::RefVector RefVector;
typedef math::ConstRefVector ConstRefVector;
typedef math::ConstRefMatrix ConstRefMatrix;

/**
 * Structure representing a task at a specific priority level in the HQP.
 * 
 *  Ax - b = 0
 *  Cx -d <= 0 
 * 
 */
struct ConstraintLevelTask {
  Matrix WE_;  // Weight matrix of equalities
  Matrix WI_;  // Weight matrix of inequalities
  Matrix A_;
  Vector b_;
  Matrix C_;
  Vector d_;
};

class Solver_HQP_qpoases : public SolverHQPBase {

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
 public:

  Solver_HQP_qpoases(const std::string& name);

  ~Solver_HQP_qpoases();

  void resize(unsigned int n, unsigned int neq, unsigned int nin) override;

  /** Solve the given Hierarchical Quadratic Program */
  const HQPOutput& solve(const HQPData& problemData) override;

  /** Retrieve the matrices describing a QP problem from the problem data. */
  void retrieveQPData(const HQPData& problemData, const bool hessianRegularization = true) override;

  /** Get the objective value of the last solved problem. */
  double getObjectiveValue() override;

private:

  /** Update the solution xStar projecting the previous solution on the Kernel*/
  inline void updateXstar() {m_xStar += m_Zp * m_sol.head(m_nDecisionVariables); }

  void initializeVariables();

  /** Update the solver state Zp and accumulation variables */
  void updateSolver();

  /** Solve QP problem for the i-th priority level */
  void solveQP(bool &isStable);

  void generateHmatrix();
  void generateDmatrix();
  void generateCvector();
  void generateFvector();

  bool m_firstTask = true;

  qpOASES::Options QP_options;

  /** Hessian regularization factor */
  double m_hessian_regularization = 1e-12;

  /* Last QP output status */
  HQPStatus m_lastQpStatus;

  /** Common matrices */
  Matrix m_identityNs;
  Matrix m_zeroNsNd;

  /** Number of slack variables */
  size_t m_nSlackVariables;

  /** Number of Decision Variables */
  size_t m_nDecisionVariables = 0;

  /** Current priority level index */
  int m_p = 0;

  /** Total number of priority levels */
  size_t m_nPriorityLevels = 0;

  /** Number of QP decision variables including slack */
  int m_nQpDecisionVariables = 0;

  /** Number of QP constraints */
  int m_nQpConstraints = 0;

  /** Container for tasks in current priority level */
  std::vector<ConstraintLevelTask> m_currentLevelTasks;

  /** Kernel of higher priority tasks */
  Matrix m_Zp;

  /** Hessian Matrix */
  Matrix m_Hpp1;

  /** Gradient vector */
  Vector m_cpp1;

  /** Inequalities constraints matrix */
  Matrix m_Dpp1;

  /** Inequalities constraints vector */
  Vector m_fpp1;

  /** Accumulatin matrix of equalities */
  Matrix m_Dacc;

  /** Accumulation vector of equalities */
  Vector m_facc;

  /** Accumulation vector of inequalities slack variables */
  Vector m_vacc;

  /** Intermediate solution of the HQP */
  Vector m_sol;

  /** Final solution of the HQP */
  Vector m_xStar;
};

}  // namespace solvers
}  // namespace tsid

#endif  // QPOASES_FOUND
#endif  // ifndef __invdyn_solvers_hqp_qpoases_hpp__

