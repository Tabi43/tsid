//
// Solver_HQP_qpoases.cpp  (full file to paste)
//
// Debug instrumentation focused on:
//  - feasibility of accumulated constraints at level 2 (fdxv >= 0 check for dx=0)
//  - consistency of accumulation after updateSolver (Dacc*xStar <= facc+vacc)
//  - numerical diagnostics (rank(DaccZp), eigen(H) at level 2)
//  - robust status handling when qpOASES::init fails
//

#include "tsid/solvers/solver-HQP-qpoases.hpp"
#include "tsid/math/utils.hpp"
#include "tsid/utils/stop-watch.hpp"

#include <Eigen/SVD>
#include <Eigen/Eigenvalues>

using namespace tsid::math;
using namespace tsid::solvers;
using namespace Eigen;

Solver_HQP_qpoases::Solver_HQP_qpoases(const std::string& name)
    : SolverHQPBase(name) {
  m_nSlackVariables = 0;
  m_nDecisionVariables = 0;
  m_nQpDecisionVariables = 0;
  m_nQpConstraints = 0;

  QP_options.setToMPC();
  QP_options.printLevel = qpOASES::PL_NONE;
}

Solver_HQP_qpoases::~Solver_HQP_qpoases() {}

void Solver_HQP_qpoases::generateHmatrix() {
  const size_t H_size = m_nDecisionVariables + m_nSlackVariables;
  Matrix Hpp1(H_size, H_size);
  Matrix Hpp1tl = Matrix::Zero(m_nDecisionVariables, m_nDecisionVariables);

  const auto& T = m_currentLevelTasks[m_p];

  if (T.A_.rows() > 0) {
    const Matrix AZ = T.A_ * m_Zp;     // (eq_rows x nd)
    const Matrix WAZ = T.WE_ * AZ;     // (eq_rows x nd)
    Hpp1tl.noalias() = AZ.transpose() * WAZ;  // (nd x nd) = (AZ)^T * WE * (AZ)

    // Regularization
    Hpp1tl.diagonal().array() += m_hessian_regularization;
  }

#ifdef TSID_DEBUG
  if (m_p == 2 && m_nDecisionVariables > 0) {
    // Ensure symmetry for eigen diagnostics (numerical)
    Matrix Hsym = 0.5 * (Hpp1tl + Hpp1tl.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix> es(Hsym);
    if (es.info() == Eigen::Success) {
      std::cout << "[DBG L2] H eig: min=" << es.eigenvalues().minCoeff()
                << " max=" << es.eigenvalues().maxCoeff()
                << " reg=" << m_hessian_regularization << std::endl;
    } else {
      std::cout << "[DBG L2] H eig: solver failed" << std::endl;
    }
  }
#endif

  // Full Hessian includes slack quadratic penalty (I)
  Hpp1 << Hpp1tl, m_zeroNsNd.transpose(),
          m_zeroNsNd, m_identityNs;

  m_Hpp1 = Hpp1;
}

void Solver_HQP_qpoases::generateDmatrix() {
  const size_t D_rows = 2 * m_nSlackVariables + m_Dacc.rows();
  const size_t D_cols = m_nDecisionVariables + m_nSlackVariables;

  Matrix Dpp1 = Matrix::Zero(D_rows, D_cols);

  const Matrix zero_right = Matrix::Zero(m_Dacc.rows(), m_nSlackVariables);
  const Matrix DaccZp = m_Dacc * m_Zp;  // (acc_rows x nd)

  Matrix Dpp1Zp;
  const auto& T = m_currentLevelTasks[m_p];

  if (T.C_.rows() > 0) {
    Dpp1Zp = T.C_ * m_Zp;  // (ns x nd)
  } else {
    Dpp1Zp = Matrix::Zero(0, m_nDecisionVariables);
  }

#ifdef TSID_DEBUG
  if (m_p == 2 && m_Dacc.rows() > 0) {
    std::cout << "[DBG L2] DaccZp dims: " << DaccZp.rows() << "x" << DaccZp.cols() << std::endl;
    // SVD rank/conditioning estimate (thin)
    Eigen::JacobiSVD<Matrix> svd(DaccZp, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto s = svd.singularValues();
    const double smax = (s.size() > 0) ? s[0] : 0.0;
    const double smin = (s.size() > 0) ? s[s.size() - 1] : 0.0;
    const double tol = 1e-10 * std::max(1.0, smax);
    int rank = 0;
    for (int i = 0; i < s.size(); ++i) if (s[i] > tol) rank++;
    std::cout << "[DBG L2] DaccZp svd: smax=" << smax
              << " smin=" << smin
              << " rank~" << rank
              << " tol=" << tol << std::endl;
  }
#endif

  // Block form:
  // [ C*Z   -I ]
  // [ DaccZ  0 ]
  // [  0    -I ]   (s >= 0)
  Dpp1 << Dpp1Zp, -m_identityNs,
          DaccZp, zero_right,
          m_zeroNsNd, -m_identityNs;

  m_Dpp1 = Dpp1;
}

void Solver_HQP_qpoases::generateCvector() {
  const size_t c_size = m_nDecisionVariables + m_nSlackVariables;
  Vector cpp1(c_size);
  const Vector zero_bottom = Vector::Zero(m_nSlackVariables);

  Vector cpp1u(m_nDecisionVariables);

  const auto& T = m_currentLevelTasks[m_p];

  if (T.A_.rows() > 0) {
    const Matrix AZ = T.A_ * m_Zp;             // (eq_rows x nd)
    const Vector r0 = T.A_ * m_xStar - T.b_;   // (eq_rows)
    const Vector Wr0 = T.WE_ * r0;             // (eq_rows)
    cpp1u.noalias() = AZ.transpose() * Wr0;    // (nd)
  } else {
    cpp1u.setZero();
  }

  cpp1 << cpp1u, zero_bottom;
  m_cpp1 = cpp1;
}

void Solver_HQP_qpoases::generateFvector() {
  const size_t hf_size = 2 * m_nSlackVariables + m_Dacc.rows();
  Vector hfpp1(hf_size);
  const Vector zero_bottom = Vector::Zero(m_nSlackVariables);

  // Accumulated constraints RHS in reduced form:
  // DaccZp*dx <= facc - Dacc*xStar + vacc
  const Vector fdxv = m_facc - m_Dacc * m_xStar + m_vacc;

  const auto& T = m_currentLevelTasks[m_p];

  Vector fmdx;
  if (T.C_.rows() > 0) {
    // New constraints RHS:
    // C*Z*dx - s <= d - C*xStar
    fmdx = T.d_ - T.C_ * m_xStar;
  } else {
    fmdx = Vector::Zero(0);
  }

#ifdef TSID_DEBUG
  // Key feasibility check at Level 2:
  // If dx=0 then constraints are 0 <= fdxv => feasible iff min(fdxv) >= 0
  if (m_p == 2 && fdxv.size() > 0) {
    Eigen::Index idx_min = 0;
    const double min_f = fdxv.minCoeff(&idx_min);
    const double max_f = fdxv.maxCoeff();
    int negCount = 0;
    for (int i = 0; i < fdxv.size(); ++i) if (fdxv[i] < -1e-9) negCount++;

    std::cout << "[DBG L2] fdxv: size=" << fdxv.size()
              << " min=" << min_f << " (idx=" << idx_min << ")"
              << " max=" << max_f
              << " negCount(<-1e-9)=" << negCount << std::endl;

    const double dacc_x = (m_Dacc.row(idx_min) * m_xStar)(0);
    std::cout << "[DBG L2] worst row components: facc=" << m_facc[idx_min]
              << "  -Dacc*xStar=" << -dacc_x
              << "  vacc=" << m_vacc[idx_min] << std::endl;

    std::cout << "[DBG L2] dx=0 feasible iff min(fdxv)>=0 -> "
              << ((min_f >= -1e-9) ? "YES" : "NO") << std::endl;
  }
#endif

  hfpp1 << fmdx, fdxv, zero_bottom;
  m_fpp1 = hfpp1;
}

void Solver_HQP_qpoases::initializeVariables() {
  const auto& T = m_currentLevelTasks[m_p];
  m_nSlackVariables = T.C_.rows();

  if (m_firstTask) {
    // Decision variables are full size at first level
    if (T.A_.rows() > 0) {
      m_nDecisionVariables = T.A_.cols();
    } else if (T.C_.rows() > 0) {
      m_nDecisionVariables = T.C_.cols();
    } else {
      m_nDecisionVariables = 0;
    }

    m_xStar = Vector::Zero(m_nDecisionVariables);
    m_Zp = Matrix::Identity(m_nDecisionVariables, m_nDecisionVariables);

    m_Dacc = Matrix::Zero(0, m_nDecisionVariables);
    m_facc = Vector::Zero(0);
    m_vacc = Vector::Zero(0);

    m_firstTask = false;
  } else {
    // Reduced optimization variables
    m_nDecisionVariables = m_Zp.cols();
  }

  m_identityNs = Matrix::Identity(m_nSlackVariables, m_nSlackVariables);
  m_zeroNsNd = Matrix::Zero(m_nSlackVariables, m_nDecisionVariables);

#ifdef TSID_DEBUG
  std::cout << "[DBG INIT] p=" << m_p
            << " nd=" << m_nDecisionVariables
            << " ns=" << m_nSlackVariables
            << " xStar.size=" << m_xStar.size()
            << " Zp=" << m_Zp.rows() << "x" << m_Zp.cols()
            << " Dacc=" << m_Dacc.rows() << "x" << m_Dacc.cols()
            << std::endl;
#endif
}

void Solver_HQP_qpoases::resize(unsigned int n, unsigned int neq, unsigned int nin) {
  // Not used for this solver
}

void Solver_HQP_qpoases::retrieveQPData(const HQPData& problemData, const bool hessianRegularization) {
  if (hessianRegularization) {
    m_hessian_regularization = 1e-8;   // aligned with TSID default order-of-magnitude
  } else {
    m_hessian_regularization = 0.0;
  }

#ifdef TSID_DEBUG
  std::cout << "[DBG] retrieveQPData: levels=" << problemData.size()
            << " hess_reg=" << m_hessian_regularization << std::endl;
#endif

  m_nPriorityLevels = problemData.size();

  m_currentLevelTasks.clear();
  m_currentLevelTasks.reserve(m_nPriorityLevels);

  for (const auto& cl : problemData) {  // each priority level
    unsigned int total_eq_rows = 0;
    unsigned int total_ineq_rows = 0;
    unsigned int n_vars = 0;

    // First pass: dimensions
    for (const auto& task_pair : cl) {
      auto constr = task_pair.second;
      if (n_vars == 0) n_vars = constr->cols();

      if (constr->isEquality()) {
        total_eq_rows += constr->rows();
      } else if (constr->isInequality()) {
        total_ineq_rows += 2 * constr->rows();
      } else if (constr->isBound()) {
        total_ineq_rows += 2 * constr->rows();
      }
    }

    ConstraintLevelTask aggregated_task;

    if (total_eq_rows > 0) {
      aggregated_task.A_ = Matrix::Zero(total_eq_rows, n_vars);
      aggregated_task.b_ = Vector::Zero(total_eq_rows);
      aggregated_task.WE_ = Matrix::Identity(total_eq_rows, total_eq_rows);
    }

    if (total_ineq_rows > 0) {
      aggregated_task.C_ = Matrix::Zero(total_ineq_rows, n_vars);
      aggregated_task.d_ = Vector::Zero(total_ineq_rows);
      aggregated_task.WI_ = Matrix::Identity(total_ineq_rows, total_ineq_rows);
    }

    unsigned int eq_row_idx = 0;
    unsigned int ineq_row_idx = 0;

    // Second pass: fill
    for (const auto& task_pair : cl) {
      auto constr = task_pair.second;
      const double& weight = task_pair.first;

#ifdef TSID_DEBUG
      std::cout << "[DBG]  - " << constr->name()
                << " w=" << weight
                << (constr->isEquality() ? " equality" :
                    constr->isInequality() ? " inequality" :
                    constr->isBound() ? " bound" : " unknown")
                << " " << constr->rows() << "x" << constr->cols()
                << std::endl;
#endif

      if (constr->isEquality()) {
        const unsigned int rows = constr->rows();
        aggregated_task.A_.middleRows(eq_row_idx, rows).noalias() = constr->matrix();
        aggregated_task.b_.segment(eq_row_idx, rows).noalias() = constr->vector();
        aggregated_task.WE_.block(eq_row_idx, eq_row_idx, rows, rows).noalias() =
            Matrix::Identity(rows, rows) * weight;
        eq_row_idx += rows;

      } else if (constr->isInequality()) {
        const unsigned int rows = constr->rows();

        // NOTE: weights for inequalities are stored but not used (by design)
        aggregated_task.WI_.block(ineq_row_idx, ineq_row_idx, 2 * rows, 2 * rows).noalias() =
            Matrix::Identity(2 * rows, 2 * rows) * weight;

        // A*x <= ub  ->  A*x - ub <= 0
        aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = constr->matrix();
        aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = constr->upperBound();
        ineq_row_idx += rows;

        // lb <= A*x  ->  -A*x + lb <= 0   => -A*x <= -lb
        aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = -constr->matrix();
        aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = -constr->lowerBound();
        ineq_row_idx += rows;

      } else if (constr->isBound()) {
        const unsigned int rows = constr->rows();

        aggregated_task.WI_.block(ineq_row_idx, ineq_row_idx, 2 * rows, 2 * rows).noalias() =
            Matrix::Identity(2 * rows, 2 * rows) * weight;

        // x <= ub
        aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = Matrix::Identity(rows, n_vars);
        aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = constr->upperBound();
        ineq_row_idx += rows;

        // -x <= -lb
        aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = -Matrix::Identity(rows, n_vars);
        aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = -constr->lowerBound();
        ineq_row_idx += rows;
      }
    }

#ifdef TSID_DEBUG
    std::cout << "[DBG] aggregated: A=" << aggregated_task.A_.rows() << "x" << aggregated_task.A_.cols()
              << " C=" << aggregated_task.C_.rows() << "x" << aggregated_task.C_.cols()
              << std::endl;
#endif

    m_currentLevelTasks.push_back(aggregated_task);
  }
}

const HQPOutput& Solver_HQP_qpoases::solve(const HQPData& problemData) {
  m_firstTask = true;
  bool isStable = true;

  retrieveQPData(problemData);

  const size_t lastTaskIndex = m_nPriorityLevels - 1;

#ifdef TSID_DEBUG
  std::cout << "**Solving HQP with " << m_nPriorityLevels << " priority levels.**" << std::endl;
#endif

  for (int p = 0; p <= static_cast<int>(lastTaskIndex); ++p) {
    m_p = p;

    initializeVariables();

    generateHmatrix();
    generateCvector();
    generateDmatrix();
    generateFvector();

#ifdef TSID_DEBUG
    std::cout << "Solving QP for level " << p
              << " | H: " << m_Hpp1.rows() << "x" << m_Hpp1.cols()
              << " g: " << m_cpp1.size()
              << " D: " << m_Dpp1.rows() << "x" << m_Dpp1.cols()
              << " f: " << m_fpp1.size()
              << std::endl;
#endif

    solveQP(isStable);

#ifdef TSID_DEBUG
    std::cout << "qp status level " << p << ": " << toString(m_lastQpStatus)
              << " isStable=" << (isStable ? "true" : "false") << std::endl;
#endif

    if (!isStable) break;

    // xStar update in full space using current Zp and dx solution head()
    updateXstar();

#ifdef TSID_DEBUG
    if (p == 1) {
    const auto& T = m_currentLevelTasks[m_p];
    if (T.C_.rows() > 0) {
        const Eigen::VectorXd s = m_sol.tail(m_nSlackVariables);
        Eigen::VectorXd res = T.C_ * m_xStar - (T.d_ + s); // deve essere <= 0
        Eigen::Index idx = 0;
        double maxRes = res.maxCoeff(&idx);

        std::cout << "[DBG L1 CHECK] max(C*xStar-(d+s))=" << maxRes
                << " idx=" << idx
                << "  (C*xStar)=" << (T.C_.row(idx)*m_xStar)(0)
                << "  d=" << T.d_[idx]
                << "  s=" << s[idx]
                << std::endl;
    }
    }
    std::cout << "[DBG] xStar norm=" << m_xStar.norm() << " (size=" << m_xStar.size() << ")" << std::endl;
#endif

    if (p != static_cast<int>(lastTaskIndex)) {
      updateSolver();
    }
  }

  // Always return a full-size solution vector (xStar)
  m_output.status = m_lastQpStatus;
  m_output.x = m_xStar;

#ifdef TSID_DEBUG
  std::cout << "**HQP completed with status: " << toString(m_output.status) << "**" << std::endl;
#endif

  return m_output;
}

void Solver_HQP_qpoases::solveQP(bool& isStable) {
  const size_t nVar = m_nDecisionVariables + m_nSlackVariables;
  const size_t nCon = m_fpp1.size();

  qpOASES::QProblem qpProblem(nVar, nCon);
  qpProblem.setOptions(QP_options);

#ifdef TSID_DEBUG
  qpProblem.setPrintLevel(qpOASES::PL_HIGH);
#else
  qpProblem.setPrintLevel(qpOASES::PL_NONE);
#endif

  int nWSR = 100;

  // WARNING: qpoases expects row-major contiguos arrays
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Hrm = m_Hpp1;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Arm = m_Dpp1;

  // Variable bounds (recommended: enforce s >= 0 here)
  Eigen::VectorXd lb = Eigen::VectorXd::Constant(nVar, -qpOASES::INFTY);
  Eigen::VectorXd ub = Eigen::VectorXd::Constant(nVar,  qpOASES::INFTY);

  if (m_nSlackVariables > 0) {
    lb.tail(m_nSlackVariables).setZero();     // s >= 0
    // ub.tail(m_nSlackVariables).setConstant(qpOASES::INFTY);
  }

  // Constraint bounds: -INF <= A x <= f
  Eigen::VectorXd lbA = Eigen::VectorXd::Constant(nCon, -qpOASES::INFTY);
  Eigen::VectorXd ubA = m_fpp1;

#ifdef TSID_DEBUG
  std::cout << "Calling qpOASES init..." << std::endl;
#endif

  // qpOASES solves:
  // min 0.5*x'*H*x + g'*x
  // s.t. lbA <= A*x <= ubA
  //      lb  <= x   <= ub
  qpOASES::returnValue qp_status =
      qpProblem.init(Hrm.data(), m_cpp1.data(),
                     Arm.data(),
                     lb.data(), ub.data(),    // lb, ub
                     lbA.data(), ubA.data(),   // lbA, ubA
                     nWSR);

#ifdef TSID_DEBUG
  std::cout << "\nqpOASES returned: " << qp_status << " (0 = SUCCESS)" << std::endl;
  std::cout << "===================\n" << std::endl;
#endif

  if (qp_status != qpOASES::SUCCESSFUL_RETURN) {
    isStable = false;
    // Avoid leaving a stale status from previous successful QP
    m_lastQpStatus = HQP_STATUS_INFEASIBLE;

#ifdef TSID_DEBUG
    std::cout << "[DBG] qpOASES init failed: qp_status=" << qp_status
              << " p=" << m_p
              << " nVar=" << nVar
              << " nCon=" << nCon
              << " f.min=" << (m_fpp1.size() ? m_fpp1.minCoeff() : 0.0)
              << " f.max=" << (m_fpp1.size() ? m_fpp1.maxCoeff() : 0.0)
              << std::endl;
#endif
    return;
  }

  m_sol = Vector::Zero(nVar);

  qpOASES::returnValue sol_status = qpProblem.getPrimalSolution(m_sol.data());

#ifdef TSID_DEBUG
  if(m_Dpp1.rows() > 0) {
    Eigen::VectorXd viol = (m_Dpp1 * m_sol) - m_fpp1;
    std::cout << "[DBG QP] max(Ax-ubA)=" << viol.maxCoeff() << std::endl;
  }
#endif

  switch (sol_status) {
    case qpOASES::SUCCESSFUL_RETURN:
      m_lastQpStatus = HQP_STATUS_OPTIMAL;
      break;
    case qpOASES::RET_QP_INFEASIBLE:
      m_lastQpStatus = HQP_STATUS_INFEASIBLE;
      break;
    case qpOASES::RET_QP_UNBOUNDED:
      m_lastQpStatus = HQP_STATUS_UNBOUNDED;
      break;
    case qpOASES::RET_MAX_NWSR_REACHED:
      m_lastQpStatus = HQP_STATUS_MAX_ITER_REACHED;
      break;
    default:
      m_lastQpStatus = HQP_STATUS_UNKNOWN;
      break;
  }

  isStable = (qp_status == qpOASES::SUCCESSFUL_RETURN) &&
             (sol_status == qpOASES::SUCCESSFUL_RETURN);
}

void Solver_HQP_qpoases::updateSolver() {
  const auto& T = m_currentLevelTasks[m_p];

  // Accumulate constraints and store optimal slack for this level
  m_Dacc = mvstack(m_Dacc, T.C_);
  m_facc = vvstack(m_facc, T.d_);
  m_vacc = vvstack(m_vacc, m_sol.tail(m_nSlackVariables));

#ifdef TSID_DEBUG
  // Consistency check: Dacc*xStar <= facc + vacc  (all rows)
  if (m_Dacc.rows() > 0) {
    Eigen::VectorXd viol = (m_Dacc * m_xStar) - (m_facc + m_vacc);
    std::cout << "[DBG ACC] Dacc*xStar-(facc+vacc): max=" << viol.maxCoeff()
              << " min=" << viol.minCoeff() << std::endl;
  }
  if (m_nSlackVariables > 0) {
    Eigen::VectorXd s = m_sol.tail(m_nSlackVariables);
    std::cout << "[DBG SLACK] s: size=" << s.size()
              << " min=" << s.minCoeff()
              << " max=" << s.maxCoeff() << std::endl;
  }
#endif

  // Update nullspace projector for next priority level if equalities exist
  if (T.A_.rows() > 0) {
    m_Zp = m_Zp * (T.A_ * m_Zp).fullPivLu().kernel();
  }
}

double Solver_HQP_qpoases::getObjectiveValue() {
  return 0.0;  // TODO
}
