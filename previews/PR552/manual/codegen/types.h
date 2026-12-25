#ifndef DAQP_TYPES_H
# define DAQP_TYPES_H

# ifdef __cplusplus
extern "C" {
# endif // ifdef __cplusplus

#ifdef DAQP_SINGLE_PRECISION
typedef float c_float;
#else
typedef double c_float;
#endif

typedef struct{

    // Data for the QP problem
    //
    // min  0.5 x'*H*x + f'x
    // s.t   lb  <=  x  <= ub
    //       lbA <= A*x <= ubA
    //
    // n  - dimension of x
    // m  - total number of constraints
    // ms - number of simple bounds
    // blower = [lb; lbA];
    // bupper = [ub; ubA];
    // (The number of rows in A is hence m-ms)

    // sense define the state of the constraints
    // (active, immutable, upper/lower, soft, binary).

    int n;
    int m;
    int ms;

    const c_float* H;
    const c_float* f;

    const c_float* A;
    const c_float* bupper;
    const c_float* blower;

    int* sense;

    // Hierarchical QP
    const int* break_points;
    int nh;
    // Extra flags for problem
    int problem_type; // 1 == AVI otherwise QP
}DAQPProblem;

typedef struct{
    c_float primal_tol;
    c_float dual_tol;
    c_float zero_tol;
    c_float pivot_tol;
    c_float progress_tol;

    int cycle_tol;
    int iter_limit;
    c_float fval_bound;

    c_float eps_prox;
    c_float eta_prox;

    c_float rho_soft;

    c_float rel_subopt;
    c_float abs_subopt;

    c_float sing_tol;
    c_float refactor_tol;
    c_float time_limit;

    // Linear weight for soft constraints, 0 gives a pure quadratic penalty
    c_float w_soft;

    // Equality-reduction policy: DAQP_EQ_REDUCTION_{OFF,AUTO,ON}
    int eq_reduction;

    // Presolve mixed-integer problems when they are set up or updated (1) or not (0)
    int presolve;
}DAQPSettings;


typedef struct{
    int bin_id;
    int depth;
    int WS_start;
    int WS_end;
    c_float lb; // Lower bound on internal objective
}DAQPNode;

typedef struct{
    int* bin_ids;
    int nb;
    int neq;

    DAQPNode* tree;
    int  n_nodes;

    int* tree_WS;
    int nWS;
    int n_clean;
    int* fixed_ids;

    int nodecount;
    int itercount;

    int* root_WS; // Working set of the latest root relaxation (warm starts the next solve)
    int n_root_WS;

    c_float* RinvD; // Diagonal R of an LP with a singular Hessian (see daqp_bnb_prox)
    c_float* reg; // eps_j of the regularization eps_j/2*x_j^2 in daqp_bnb_prox
    c_float* xtmp; // Workspace for x
    DAQPProblem* ps_qp; // Presolved copy of the problem (see daqp_presolve)
    int* mark; // Workspace for daqp_bnb_restore_ws, one per constraint (NULL: working sets are rebuilt)
}DAQPBnB;

typedef struct{
    int is_symmetric;
    int retry_rho_needed;

    c_float* Hsym;
    c_float* Hs_rho;
    c_float* H_rho;
    int H_rho_factored;
    c_float eps_kkt; // > 0: H is singular and LU_H factors H + eps_kkt*I
    int kkt_inexact;
    int* P_H2;

    c_float* LU_H;
    int* P_H;

    c_float* kkt_buffer;
    int* P_S;
    int* kkt_WS; // Working set of the LU factors of S in kkt_buffer
    int kkt_nAS; // (-1 if none)
    c_float* kkt_raw; // Unfactored S for kkt_WS (stride n)
    c_float* kkt_raw_old;
    int* kkt_pos;
    c_float* Hinv_f;
    int Hinv_f_valid;
    int viol; // Violation from daqp_check_optimal_avi: -1-i for WS[i], 2*id+is_upper for id

    c_float* HinvAT; // Rows H^{-1}a_i, computed lazily
    int* HinvAT_valid;
    int HinvAT_m, HinvAT_n; // Allocated dimensions

    c_float* xtemp;
    c_float* Hx;
    c_float* x;
    c_float* y;
    c_float* unit; // Scratch
    c_float* lam_buffer; // Duals saved during the KKT shortcut

    c_float rho;
    c_float* Sinv; // Inverse of S for kkt_WS (stride n), updated by rank-one changes
    int Sinv_valid; // (formed from the LU of S when first updated)
}DAQPAVI;

/*
 * The parts of the workspace that describe the LDP that is solved. An
 * equality elimination keeps a second set for its reduced problem, which is
 * swapped into the workspace while that problem is formed or solved, so that
 * the solvers only ever see an ordinary problem.
 */
typedef struct{
    DAQPProblem* qp;
    int n;
    int m;
    int ms;
    c_float *M;
    c_float *dupper;
    c_float *dlower;
    c_float *Rinv;
    c_float *RinvD;
    c_float *v;
    c_float *scaling;
    c_float *Mu;
    int *sense;
    c_float *rho_ls;
    c_float *rho_us;
    c_float *w_ls;
    c_float *w_us;
    int state;
    int n_prox;
    int *bin_ids; // Binary constraints (if BnB)
    int nb;
}DAQPLDPData;

/*
 * Elimination of equality constraints, applied to the QP before it is turned
 * into an LDP (see eq_elim.c).
 *
 * The equality constraints A_E x = b_E are eliminated through x = xp + W w,
 * where the columns of W span the null space of A_E and xp is a particular
 * solution. If the reduced Hessian is positive definite, W is chosen with
 * W'HW = I and xp as the minimizer over the equality constraints, so that the
 * reduced problem is min 0.5||w||^2 over the remaining constraints (no
 * factorization is needed to form its LDP). Otherwise W is orthonormal and the
 * reduced problem keeps the Hessian W'HW (a singular QP, an LP, or an AVI).
 */
typedef struct{
    int n;  // Number of primal variables of the original problem
    int m;  // Number of constraints of the original problem
    int ms; // Number of simple bounds of the original problem
    int neq; // Number of eliminated equality constraints
    int nz; // Number of variables of the reduced problem (n-neq)
    int mr; // Number of constraints of the reduced problem
    int ndrop; // Number of constraints that the equalities imply
    int ncand; // Number of equality candidates
    int path; // DAQP_EQ_PATH_*
    int metric; // Diagonal Hessian (QR in the metric of H)
    int active; // A reduction is formed
    int error; // Exit flag if the latest right-hand side is infeasible (else 0)
    int installed; // The reduced problem is in the workspace

    int* eq_ids; // Eliminated equalities (ascending)
    int* cand_ids; // Candidates that the reduction was formed for
    int* keep; // Original index of each constraint of the reduced problem
    int* drop_ids; // Constraints that are implied by the equalities
    c_float* V; // Householder vectors (leading neq columns), then Z = Q2
    c_float* tau; // Householder scalars
    c_float* s_eq; // Normalization of the eliminated equalities
    c_float* R; // Triangular factor of the (normalized) A_E' (packed by columns)
    c_float* dsq; // H^{-1/2} for a diagonal Hessian
    c_float* W; // Null-space basis (n x nz, row major)
    c_float* xp; // Particular solution
    c_float fp; // Objective function value at xp
    c_float* tmp; // Scratch of size 3n

    /*
     * For a warm-started workspace, xp, H xp, and the shifts of the bounds are
     * linear in b_E and f. The response to each equality with a nonzero
     * right-hand side is kept (cols[k] = [xp_k (n), H xp_k (n), shift_k (mr)],
     * formed when first needed), as is the response to f (xf, gf, df).
     */
    c_float** cols;
    int ncols; // Number of entries in cols
    c_float* xf;
    c_float* gf;
    c_float* df;
    c_float* sh;
    int f_valid;

    // The reduced problem and the storage of its data
    DAQPProblem qp;
    c_float* Hr;
    c_float* fr;
    c_float* Ar;
    c_float* bur;
    c_float* blr;
    int* sr;
    c_float* rho_r; // Soft weights of the reduced constraints (one block)
    // The LDP of the problem that is not in the workspace (the reduced one,
    // unless it is installed)
    DAQPLDPData other;
}DAQPEqElim;

// Implicit M for the general constraints (e.g. multistage.c): rows of the working set
// and products M*u are computed on demand
typedef struct{
    void* data;
    // Row id of M (only the first *len entries can be nonzero; valid while id is active)
    const c_float* (*row)(void* data, const int id, int* len);
    // Mu = M*u for all general constraints
    void (*product)(void* data, const c_float* u, c_float* Mu);
    // Proximal-point iterations (prox_center NULL: unsupported), Hessian + prox_eps*I:
    c_float prox_eps;
    void (*prox_center)(void* data); // LDP of the next inner problem around the center
    c_float (*prox_primal)(void* data); // Solution becomes the center; returns its change
}DAQPMOperator;

/*
 * Hierarchy of a hierarchical QP (see hierarchical.c): level i is formed by the
 * constraints [break_points[i-1], break_points[i]), and level 0 is hard. The
 * reflection of coordinate k is V[k*n-k*(k-1)/2 : +n-k] (with scalar tau[k]).
 */
typedef struct{
    int nh; // Number of levels
    const int* break_points; // (not owned)

    c_float* M; // Rows of all constraints, simple bounds included (m x n)
    c_float* Mu; // M*u (m)
    c_float* V; // Householder vectors of the eliminations (packed, n(n+1)/2)
    c_float* tau; // Householder scalars (n)
}DAQPHierarchy;

typedef struct{
    DAQPProblem* qp;
    // LDP data
    int n; // Number of primal variables
    int m; // Number of constraints
    int ms; // Number of simple bounds
    c_float *M; // M' M is the Hessian of the dual objective function (dimensions: n x m)
    c_float *dupper; // Linear part of dual objective function (dimensions: m x 1)
    c_float *dlower; // Linear part of dual objective function (dimensions: m x 1)
    c_float *Rinv; // Inverse of upper cholesky factor of primal Hessian
    c_float *v; // v = R'\f (used to transform QP to LDP
    int *sense; // State of constraints
    c_float *scaling; // normalizations
    c_float *RinvD; // in case Rinv is diagonal


    // Iterates
    c_float *x; // The final primal solution
    c_float *xold; // The latest primal solution (used for proximal-point iteratios)

    c_float* lam; // Dual iterate
    c_float* lam_star; // Current constrained stationary point
    c_float* u; // Stores Mk' lam_star
    c_float fval;
    c_float fval_offset; // Constant term of the objective (for branch and bound)

    // LDL factors (Mk Mk' = L D L')
    c_float *L;
    c_float *D;
    // Intermittent variables (LDL')
    c_float* xldl; // Solution to L xdldl = -dk
    c_float* zldl; // zldl_i = xldl_i/D_i
    int reuse_ind; // How much work that can be saved when solving Mk Mk' lam* = -dk

    int *WS; // Working set, size: maximum number of constraints (n+ns+1)
    int n_active; // Number of active contraints

    int iterations;
    int sing_ind; // Flag for denoting whether Mk Mk' is singular or not

    // Proximal support. Diagonal Hessians can regularize individual
    // directions; dense singular Hessians use a full shift for stability.
    int* prox_mask;
    int  n_prox; // Number of directions that needed regularization


    // Largest violation of a soft constraint in the returned solution
    c_float soft_slack;

    // Settings
    DAQPSettings* settings;

    // BnB
    DAQPBnB* bnb;
    int outer_iter; // Outer iterations (proximal and AVI solvers)
    // Hierarchical QP (NULL if not hierarchical)
    DAQPHierarchy* hierarchy;
    // AVI
    DAQPAVI* avi;
    // Equality elimination (NULL if the LDP is not reduced)
    DAQPEqElim* eq;
    // Timer (used for time limit checking, set externally by daqp_solve)
    void *timer;
    // M*u from the latest feasibility scan (length m-ms); NULL disables batching
    c_float *Mu;

    /* Penalties of the soft constraints, in the scale of the original problem:
     * the objective gains w*s + s^2/(2*rho) per violated side, so w is the
     * linear (L1) weight and rho the *reciprocal* quadratic (L2) one (see the
     * documentation on soft constraints). A zero entry selects settings->w_soft
     * and settings->rho_soft, which is what every soft constraint uses when
     * DAQP_NO_SOFT_WEIGHTS is set.
     *
     * The arrays are NULL until daqp_allocate_soft_weights is called, so a
     * solve with uniform weights neither spends the memory nor reads them, and
     * they are last in the workspace to preserve the offsets of the fields
     * above and keep the layout common to builds with and without support.
     */
    c_float *rho_ls; // Reciprocal quadratic weight (default settings->rho_soft)
    c_float *rho_us;
    c_float *w_ls; // Linear weight (default settings->w_soft)
    c_float *w_us;

    int state;

    // Implicit M (NULL if M is formed); last, to keep the layout above
    DAQPMOperator* Mop;
}DAQPWorkspace;

# ifdef __cplusplus
}
# endif // ifdef __cplusplus

#endif //ifndef DAQP_TYPES_H
