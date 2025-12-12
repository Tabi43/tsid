//
//
//

#include "tsid/solvers/solver-HQP-qpoases.hpp"
#include "tsid/math/utils.hpp"
#include "tsid/utils/stop-watch.hpp"

using namespace tsid::math;
using namespace tsid::solvers;
using namespace Eigen;

Solver_HQP_qpoases::Solver_HQP_qpoases(const std::string& name): SolverHQPBase(name) {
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

    const auto& T = m_currentLevelTasks[m_p]; // Assuming single aggregated task per level

    if(T.A_.rows() > 0) {
        Matrix AZ = T.A_ * m_Zp;
        Matrix WAZ = T.WE_ * AZ;
        Hpp1tl = AZ.transpose() * WAZ; // A*Z^T * WE * A*Z
        //Hpp1tl = AZ.transpose() * AZ;

        Hpp1tl += Matrix::Identity(m_nDecisionVariables, m_nDecisionVariables) * m_hessian_regularization;
    }

    Hpp1 << Hpp1tl, m_zeroNsNd.transpose(), 
            m_zeroNsNd, m_identityNs;

    m_Hpp1 = Hpp1;
}

void Solver_HQP_qpoases::generateDmatrix() {
    const size_t D_rows = 2*m_nSlackVariables + m_Dacc.rows();
    const size_t D_cols = m_nDecisionVariables + m_nSlackVariables;

    Matrix Dpp1 = Matrix::Zero(D_rows, D_cols);
    Matrix zero_right = Matrix::Zero(m_Dacc.rows(), m_nSlackVariables);
    Matrix DaccZp = m_Dacc * m_Zp;

    Matrix Dpp1Zp;

    const auto& T = m_currentLevelTasks[m_p]; // Assuming single aggregated task per level

    if(T.C_.rows() > 0) {
        Dpp1Zp = T.C_ * m_Zp;
    } else {
        Dpp1Zp = Matrix::Zero(0, m_nDecisionVariables);
    }

    Dpp1 << Dpp1Zp, -m_identityNs, 
             DaccZp, zero_right, 
             m_zeroNsNd, -m_identityNs;

    m_Dpp1 = Dpp1;
}

void Solver_HQP_qpoases::generateCvector() {
    const size_t c_size = m_nDecisionVariables + m_nSlackVariables;
    Vector cpp1(c_size);
    Vector zero_bottom = Vector::Zero(m_nSlackVariables);

    Vector cpp1u(m_nDecisionVariables);

    const auto& T = m_currentLevelTasks[m_p]; // Assuming single aggregated task per level

    if(T.A_.rows() > 0) {
        Matrix AZ = T.A_ * m_Zp;
        Vector r0 = T.A_ * m_xStar - T.b_;
        Vector Wr0 = T.WE_ * r0;
        cpp1u = AZ.transpose() * Wr0; // A*Z^T * WE * (A*xStar - b)
        //cpp1u = (T.A_ * m_Zp).transpose() * (T.A_ * m_xStar - T.b_);
    } else {
        cpp1u = Vector::Zero(m_nDecisionVariables);
    }

    cpp1 << cpp1u, zero_bottom;
    m_cpp1 = cpp1;
}

void Solver_HQP_qpoases::generateFvector() {
    const size_t hf_size = 2 * m_nSlackVariables + m_Dacc.rows();
    Vector hfpp1(hf_size);
    Vector zero_bottom = Vector::Zero(m_nSlackVariables);

    Vector fdxv = m_facc - m_Dacc * m_xStar + m_vacc;

    const auto& T = m_currentLevelTasks[m_p]; // Assuming single aggregated task per level

    Vector fmdx;
    if(T.C_.rows() > 0) {
        fmdx = T.d_ - T.C_ * m_xStar;
    } else {
        fmdx = Vector::Zero(0);
    }

    hfpp1 << fmdx, fdxv, zero_bottom;
    m_fpp1 = hfpp1;
}

/**  */
void Solver_HQP_qpoases::initializeVariables() {

    const auto& T = m_currentLevelTasks[m_p];
    m_nSlackVariables = T.C_.rows();
    
    if(m_firstTask) {
        // Initialize from first equality constraint or inequality if no equalities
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
        // Optimize for those varibles free to move
        m_nDecisionVariables = m_Zp.cols();
    }

    m_identityNs = Matrix::Identity(m_nSlackVariables, m_nSlackVariables);
    m_zeroNsNd = Matrix::Zero(m_nSlackVariables, m_nDecisionVariables);
}

void Solver_HQP_qpoases::resize(unsigned int n, unsigned int neq, unsigned int nin) {
    // Not useful for this solver
}

/** Controllata ed è corretta. Trasforma la task TSID in Task "ETH" */
void Solver_HQP_qpoases::retrieveQPData(const HQPData& problemData, const bool hessianRegularization) {

    if(hessianRegularization) {
        m_hessian_regularization = 1e-12;
    } else {
        m_hessian_regularization = 0.0;
    }

    // Set the number of priority levels
    m_nPriorityLevels = problemData.size();
    
    // Clear the container for all priority levels
    m_currentLevelTasks.clear();
    m_currentLevelTasks.reserve(m_nPriorityLevels);

    for (const auto& cl : problemData) {  // priority level        
        
        // Count total equalities and inequalities for this priority level
        unsigned int total_eq_rows = 0;
        unsigned int total_ineq_rows = 0;
        unsigned int n_vars = 0;
        
        // First pass: count dimensions
        for (const auto& task_pair : cl) {
            auto constr = task_pair.second;
            
            // Set number of decision variables
            if (n_vars == 0) {
                n_vars = constr->cols();  // Get number of variables from first constraint
            }
            
            if (constr->isEquality()) {
                total_eq_rows += constr->rows();
            } else if (constr->isInequality()) {
                total_ineq_rows += 2 * constr->rows();  // Each inequality becomes 2 constraints
            } else if (constr->isBound()) {
                total_ineq_rows += 2 * constr->rows();  // Each bound becomes 2 constraints
            }
        }
        
        // Create single aggregated task for this priority level
        ConstraintLevelTask aggregated_task;

        // TODO: weigths not consider at the moment
        
        // Initialize matrices with correct dimensions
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
        
        // Second pass: fill the matrices
        unsigned int eq_row_idx = 0;
        unsigned int ineq_row_idx = 0;
        
        for (const auto& task_pair : cl) {
            auto constr = task_pair.second;
            const double& weight = task_pair.first;
            
            if (constr->isEquality()) {
                // Add equality constraint: A*x = b
                unsigned int rows = constr->rows();
                aggregated_task.A_.middleRows(eq_row_idx, rows).noalias() = constr->matrix();
                aggregated_task.b_.segment(eq_row_idx, rows).noalias() = constr->vector();
                aggregated_task.WE_.block(eq_row_idx, eq_row_idx, rows, rows).noalias() = Matrix::Identity(rows, rows) * weight;
                eq_row_idx += rows;
                
            } else if (constr->isInequality()) {
                // Add inequality constraint: lb <= A*x <= ubm_xStar
                // Converted to: A*x - ub <= 0 and -A*x + lb <= 0
                unsigned int rows = constr->rows();

                aggregated_task.WI_.block(ineq_row_idx, ineq_row_idx, 2 * rows, 2 * rows).noalias() = Matrix::Identity(2 * rows, 2 * rows) * weight;
                
                // First constraint: A*x <= ub  ->  A*x - ub <= 0
                aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = constr->matrix();
                aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = constr->upperBound();
                ineq_row_idx += rows;
                
                // Second constraint: lb <= A*x  ->  -A*x + lb <= 0
                aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = -constr->matrix();
                aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = -constr->lowerBound();
                ineq_row_idx += rows;
                
            } else if (constr->isBound()) {
                // Add bound constraint: lb <= x <= ub
                // Converted to: x - ub <= 0 and -x + lb <= 0
                unsigned int rows = constr->rows();
                aggregated_task.WI_.block(ineq_row_idx, ineq_row_idx, 2 * rows, 2 * rows).noalias() = Matrix::Identity(2 * rows, 2 * rows) * weight;
                
                // First constraint: x <= ub  ->  x - ub <= 0
                aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = Matrix::Identity(rows, n_vars);
                aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = constr->upperBound();
                ineq_row_idx += rows;
                
                // Second constraint: lb <= x  ->  -x + lb <= 0
                aggregated_task.C_.middleRows(ineq_row_idx, rows).noalias() = -Matrix::Identity(rows, n_vars);
                aggregated_task.d_.segment(ineq_row_idx, rows).noalias() = -constr->lowerBound();
                ineq_row_idx += rows;
            }
        }
        
        // Add the aggregated task to the container
        m_currentLevelTasks.push_back(aggregated_task);
    }
}

const HQPOutput& Solver_HQP_qpoases::solve(const HQPData& problemData) {

    m_firstTask = true;
    bool isStable = true;

    retrieveQPData(problemData);

    const size_t lastTaskIndex = m_nPriorityLevels - 1; 

    #ifdef TSID_DEBUG
    std::cout << "Solving HQP with " << m_nPriorityLevels << " priority levels." << std::endl;
    #endif

    for(int p = 0; p <= lastTaskIndex; ++p) {
        m_p = p;    // Mark the actual priority level

        // Initialize variables for the upcoming QP problem
        initializeVariables();

        // Generate QP data for this iteration
        generateHmatrix();
        generateCvector();
        generateDmatrix();
        generateFvector();

        #ifdef TSID_DEBUG
        std::cout << "Level " << p << ": " << std::endl
                    << "Task equalities A: " << m_currentLevelTasks[m_p].A_.rows() << " x " << m_currentLevelTasks[m_p].A_.cols() << std::endl
                    << "Task equalities b: " << m_currentLevelTasks[m_p].b_.rows() << std::endl
                    << "Task inequalities C: " << m_currentLevelTasks[m_p].C_.rows() <<  " x " << m_currentLevelTasks[m_p].C_.cols() << std::endl
                    << "Task inequalities d: " << m_currentLevelTasks[m_p].d_.rows() << std::endl
                    << "Hessian matrix Hpp1: " << m_Hpp1.rows() << " x " << m_Hpp1.cols() << std::endl
                    << "Gradient vector cpp1: " << m_cpp1.rows() << std::endl
                    << "Inequality matrix Dpp1: " << m_Dpp1.rows() << " x " << m_Dpp1.cols() << std::endl
                    << "Inequality vector fpp1: " << m_fpp1.rows() << std::endl;
        #endif

        // Solve QP
        solveQP(isStable);

        if(!isStable) break;

        updateXstar();

        if(p != lastTaskIndex) {
            updateSolver();
        }

        #ifdef TSID_DEBUG
        if(isStable) {
            std::cout << "QP at level " << p << " solved successfully." << std::endl;
            std::cout << "Current solution x*: " << m_xStar.rows() << std::endl;
            std::cout << "-------------------" << std::endl;
            std::cout << "Zp matrix for next level: " << m_Zp.rows() << " x " << m_Zp.cols() << std::endl;
        } else {
            std::cout << "QP at level " << p << " is infeasible." << std::endl;
        }
        #endif  
    }

    // Make the output available
    if(isStable) {
        m_output.status = m_lastQpStatus;
        m_output.x = m_xStar;
    } else {
        m_output.status = m_lastQpStatus;
        m_output.x = Vector::Zero(m_nDecisionVariables);
    }
    return m_output;
}

void Solver_HQP_qpoases::solveQP(bool &isStable) {
    const size_t m_nQpDecisionVariables = m_nDecisionVariables + m_nSlackVariables;
    const size_t m_nQpConstraints = m_fpp1.size();

    // Create qpOASES problem
    qpOASES::QProblem qpProblem(m_nQpDecisionVariables, m_nQpConstraints);

    // Set options
    qpProblem.setOptions(QP_options);
    qpProblem.setPrintLevel(qpOASES::PL_HIGH);  // Enable debug output

    // Maximum number of calculation
    int nWSR = 100;

    #ifdef TSID_DEBUG
    std::cout << "Calling qpOASES init..." << std::endl;
    #endif
    // Initialize QP problem
    // qpOASES solves: min 0.5*x'*H*x + g'*x
    //                 s.t. lbA <= A*x <= ubA
    //                      lb <= x <= ub
    qpOASES::returnValue qp_status =
        qpProblem.init(m_Hpp1.data(), m_cpp1.data(), 
                       m_Dpp1.data(), nullptr, nullptr, 
                       nullptr, m_fpp1.data(), nWSR);

    #ifdef TSID_DEBUG    
    std::cout << std::endl <<"qpOASES returned: " << qp_status << " (0=SUCCESS)" << std::endl;
    std::cout << "===================\n" << std::endl;
    #endif

    // Check status before retrieving solution
    if (qp_status != qpOASES::SUCCESSFUL_RETURN) {
        isStable = false;
        return;
    }

    // Allocate memory for solution
    m_sol = Vector::Zero(m_nQpDecisionVariables);

    // Solve QP and store the solution in 'm_sol'
    qpOASES::returnValue sol_status = qpProblem.getPrimalSolution(m_sol.data());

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

    isStable = (qp_status == qpOASES::SUCCESSFUL_RETURN) && (sol_status == qpOASES::SUCCESSFUL_RETURN);
}

void Solver_HQP_qpoases::updateSolver() {   
    // Update the solver state Zp and accumulation variables
    const auto& T = m_currentLevelTasks[m_p]; // Assuming single aggregated task per level

    m_Dacc = mvstack(m_Dacc, T.C_);
    m_facc = vvstack(m_facc, T.d_);
    m_vacc = vvstack(m_vacc, m_sol.tail(m_nSlackVariables));

    // Update the null space projector Zp for the next priority level
    // if it has equalities
    if (T.A_.rows() > 0) {
        m_Zp = m_Zp * (T.A_ * m_Zp).fullPivLu().kernel();
    }
}

double Solver_HQP_qpoases::getObjectiveValue() {
    // Return the objective value from the last solved QP
    // This would need to be stored during the solve process
    return 0.0;  // TODO: implement proper objective value retrieval
}