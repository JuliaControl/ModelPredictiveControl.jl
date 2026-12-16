const COLLOCATION_NODE_TYPE::Type = Float64

"""
    abstract type TranscriptionMethod end

Supertype of all transcription methods for the optimization problems.

The [`ShootingMethod`](@ref) subtype includes the following concrete types:

- [`SingleShooting`](@ref)
- [`MultipleShooting`](@ref)

and the [`CollocationMethod`](@ref) subtype includes the following concrete types:

- [`TrapezoidalCollocation`](@ref) 
- [`OrthogonalCollocation`](@ref)
    
"""
abstract type TranscriptionMethod end 

"""
    abstract type ShootingMethod

Abstract subtype of [`TranscriptionMethod`](@ref) for shooting methods.
"""
abstract type ShootingMethod <: TranscriptionMethod end

"""
    abstract type CollocationMethod

Abstract subtype of [`TranscriptionMethod`](@ref) for direct collocation methods.
"""
abstract type CollocationMethod <: TranscriptionMethod end

@doc raw"""
    SingleShooting(h::Int=0)

Construct a direct single shooting [`TranscriptionMethod`](@ref) with `h`th order hold.

In the case of [`PredictiveController`](@ref) types, the decision variable in the
optimization problem is (excluding the slack ``ϵ``, and without any custom move blocking):
```math
\mathbf{Z} = \mathbf{ΔU} = \begin{bmatrix} 
    \mathbf{Δu}(k+0)                                    \\ 
    \mathbf{Δu}(k+1)                                    \\ 
    \vdots                                              \\ 
    \mathbf{Δu}(k+H_c-1)                                \end{bmatrix}
```
The `h` argument is `0` or `1`, for piecewise constant or linear manipulated inputs 
``\mathbf{u}``. Measured disturbances ``\mathbf{d}`` are always piecewise linear. This
setting is ignored for [`LinModel`](@ref) since already discretized at construction, and it
only applies for the internal predictions of MPC and MHE.

This method computes the predictions by calling the augmented discrete-time model
recursively over the prediction horizon ``H_p`` in the objective function, or by updating
the linear coefficients of the quadratic optimization for [`LinModel`](@ref). It is 
generally  more efficient for small control horizon ``H_c``, stable and mildly nonlinear
plant model/constraints. The Extended Help details transcription of 
[`MovingHorizonEstimator`](@ref) objects.

# Extended Help
!!! details "Extended Help"
    For [`MovingHorizonEstimator`](@ref), the decision variable is (excluding slack `ε`):
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{x̂_0}(k-N_k+p)                               \\
        \mathbf{Ŵ}                                          \\
        \mathbf{0_ŵ}                                        \end{bmatrix}
    = \begin{bmatrix} 
        \mathbf{x̂}_k(k-N_k+p) - \mathbf{x̂_{op}}             \\
        \mathbf{Ŵ}                                          \\
        \mathbf{0_ŵ}                                        \end{bmatrix}
    ``` 
    The vector ``\mathbf{0_ŵ}`` with `nx̂*(He-Nk)` zeros is for the unused decision variables
    at the beginning, when the data windows are growing (``N_k < H_e``). The number of
    elements in ``\mathbf{Z}`` is therefore constant. The ``\mathbf{Ŵ}`` vector is defined
    in the Extended Help of [`MovingHorizonEstimator`](@ref).
"""
struct SingleShooting <: ShootingMethod
    h::Int
    function SingleShooting(h::Int=0)
        return new(h)
    end
end

@doc raw"""
    MultipleShooting(h::Int=0; f_threads=false, h_threads=false)

Construct a direct multiple shooting [`TranscriptionMethod`](@ref) with `h`th order hold.

The decision variable of [`PredictiveController`](@ref) is (excluding ``ϵ``):
```math
\mathbf{Z} = \begin{bmatrix} \mathbf{ΔU} \\ \mathbf{X̂_0} \end{bmatrix}
```
thus it also includes the predicted states, expressed as deviation vectors from the
operating point ``\mathbf{x̂_{op}}`` (see [`augment_model`](@ref)):
```math
\mathbf{X̂_0} = \mathbf{X̂ - X̂_{op}} = \begin{bmatrix} 
    \mathbf{x̂}_i(k+1)     - \mathbf{x̂_{op}}                         \\ 
    \mathbf{x̂}_i(k+2)     - \mathbf{x̂_{op}}                         \\ 
    \vdots                                                          \\ 
    \mathbf{x̂}_i(k+H_p)   - \mathbf{x̂_{op}}                         \end{bmatrix}
```
where ``\mathbf{x̂}_i(k+j)`` is the state prediction for time ``k+j``, estimated by the
observer at time ``i=k`` or ``i=k-1`` depending on its `direct` flag. Note that 
``\mathbf{X̂_0 = X̂}`` if the operating point is zero, which is typically the case in practice
for [`NonLinModel`](@ref). See [`SingleShooting`](@ref) for details on `h` arguments.
    
This transcription computes the predictions by calling the augmented discrete-time model
in the equality constraint function recursively over ``H_p``, or by updating the linear
equality constraint vector for [`LinModel`](@ref). It is generally more efficient for large
control horizon ``H_c``, unstable or highly nonlinear models/constraints. Multithreading
with `f_threads` or `h_threads` keyword arguments can be advantageous if ``\mathbf{f}`` or 
``\mathbf{h}`` in the [`NonLinModel`](@ref) is expensive to evaluate, respectively.

Sparse optimizers like `OSQP` or `Ipopt` and sparse Jacobian computations are recommended
for this transcription method. The transcription of [`MovingHorizonEstimator`](@ref) is
provided in the Extended Help.

# Extended Help
!!! details "Extended Help"
    For [`MovingHorizonEstimator`](@ref), the decision variable is (excluding slack `ε`):
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{x̂_0}(k-N_k+p)                                       \\  
        \mathbf{X̂_0}                                                \\         
        \mathbf{0_x̂}                                                \\ 
        \mathbf{Ŵ}                                                  \\
        \mathbf{0_ŵ}                                                \end{bmatrix}
    ```
    thus the deviation value of arrival state estimate ``\mathbf{x̂_0}(k-N_k+p)`` is kept out
    of the estimated states over ``N_k``:
    ```math
    \mathbf{X̂_0} = \mathbf{X̂ - X̂_{op}} = \begin{bmatrix} 
        \mathbf{x̂}_k(k-N_k+p+1)     - \mathbf{x̂_{op}}               \\ 
        \mathbf{x̂}_k(k-N_k+p+2)     - \mathbf{x̂_{op}}               \\ 
        \vdots                                                      \\ 
        \mathbf{x̂}_k(k+p)           - \mathbf{x̂_{op}}               \end{bmatrix}
    ```
    Similarly to [`SingleShooting`](@ref), the ``\mathbf{0_x̂}`` and ``\mathbf{0_ŵ}`` vectors
    with zeros is for the unused decision variables at the beginning.
"""
struct MultipleShooting <: ShootingMethod 
    h::Int
    f_threads::Bool
    h_threads::Bool
    function MultipleShooting(h::Int=0; f_threads=false, h_threads=false)
        return new(h, f_threads, h_threads)
    end
end

@doc raw"""
    TrapezoidalCollocation(h::Int=0; f_threads=false, h_threads=false)

Construct an implicit trapezoidal [`TranscriptionMethod`](@ref) with `h`th order hold.

This is the simplest collocation method. It supports continuous-time [`NonLinModel`](@ref)
and [`NonLinModelDAE`](@ref). See [`SingleShooting`](@ref) for details on `h` arguments. For
[`NonLinModel`](@ref), the decision variables are the same as for [`MultipleShooting`](@ref),
hence similar computational costs. See the same docstring for descriptions of `f_threads`
and `h_threads` keywords. The Extended Help details the decision variables for [`NonLinModelDAE`](@ref). 

This transcription computes the predictions by calling the continuous-time model in the
equality constraint function and by using the implicit trapezoidal rule. It can handle
moderately stiff systems and is A-stable. See Extended Help for more details.

!!! warning
    Except if you construct your MPC with a [`MovingHorizonEstimator`](@ref) based on a
    `TrapezoidalCollocation` transcription, the built-in [`StateEstimator`](@ref) will
    still use the `solver` provided at the construction of the [`NonLinModel`](@ref) to
    estimate the plant states, not the trapezoidal rule.

Sparse optimizers like `Ipopt` and sparse Jacobian computations are recommended for this
transcription method.

# Extended Help
!!! details "Extended Help"
    Introducing the *left limit* ``\mathbf{a_0}`` and the *right limit* ``\mathbf{a^+}``
    of the algebraic variables (to support zero-order hold inputs), the decision vector for
    open-loop simulations of [`NonLinModelDAE`](@ref) include both vectors:
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{x_0}(k+1)                                               \\
        \mathbf{a^+}(k+0)                                               \\
        \mathbf{a_0}(k+1)                                               \end{bmatrix}
    ```
    For [`NonLinMPC`](@ref) based on [`NonLinModelDAE`](@ref), the decision vector is:
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{ΔU}                                                     \\
        \mathbf{X̂_0}                                                    \\
        \mathbf{Â_0}                                                    \\
        \mathbf{Ā}                                                      \end{bmatrix}
    , \: 
    \mathbf{Â_0} = \begin{bmatrix}
        \mathbf{â_0}(k+1)                                               \\
        \mathbf{â_0}(k+2)                                               \\
        \vdots                                                          \\
        \mathbf{â_0}(k+H_p)                                             \end{bmatrix}
    \: \text{and} \:
    \mathbf{Ā} = \begin{bmatrix}
        \mathbf{a^+}(k+0)                                               \\
        \mathbf{a^+}(k+1)                                               \\
        \vdots                                                          \\
        \mathbf{a^+}(k+H_p-1)                                           \end{bmatrix}
    ```
    and, for [`MovingHorizonEstimator`](@ref) with DAEs:
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{x̂_0}(k-N_k+p)                                           \\  
        \mathbf{X̂_0}                                                    \\         
        \mathbf{0_x̂}                                                    \\
        \mathbf{â_0}(k-N_k+p)                                           \\  
        \mathbf{Â_0}                                                    \\
        \mathbf{0_â}                                                    \\
        \mathbf{Ā}                                                      \\
        \mathbf{0_ā}                                                    \\
        \mathbf{Ŵ}                                                      \\
        \mathbf{0_ŵ}                                                    \end{bmatrix}
    , \: 
    \mathbf{Â_0} = \begin{bmatrix}
        \mathbf{â_0}(k-N_k+p+1)                                         \\
        \mathbf{â_0}(k-N_k+p+2)                                         \\
        \vdots                                                          \\
        \mathbf{â_0}(k+p)                                               \end{bmatrix}
    \: \text{and} \:
    \mathbf{Ā} = \begin{bmatrix}
        \mathbf{a^+}(k-N_k+p+0)                                         \\
        \mathbf{a^+}(k-N_k+p+1)                                         \\
        \vdots                                                          \\
        \mathbf{a^+}(k+p-1)                                             \end{bmatrix}
    ```
    See [`MultipleShooting`](@ref) for the exact definition of ``\mathbf{X̂_0}`` on the last
    two cases. All the ``\mathbf{0_{(•)}}`` are vectors with zeros for the unused decision
    variables at the beginning (``N_k < H_e``). The predicted outputs are computed from
    the left limit values ``\mathbf{â_0}``, while the variables in the ``\mathbf{Ā}`` vector
    are for the the `fq!` function. From a collocation perspective, the ``\mathbf{a^+}``
    vectors correspond to the left endpoints of the trapezoids, and ``\mathbf{â_0}``, the
    right endpoints. Recall that a `h`th order hold discretizes the manipulated input
    ``\mathbf{u}``, while the measured disturbance ``\mathbf{d}`` always uses a first-order
    hold or piecewise linear patterns.

    Note that the stochastic model of the unmeasured disturbances is strictly linear and
    discrete-time, as described in [`ModelPredictiveControl.init_estimstoch`](@ref). 
    Collocation methods require continuous-time dynamics. Because of this, and also to
    reduce the number of nonlinear constraints, the stochastic states are transcribed
    separately using a linear [`MultipleShooting`](@ref) method. See [`con_nonlinprogeq!`](@ref)
    and [`con_nonlinprogeq_mhe!`](@ref) for more details.
"""
struct TrapezoidalCollocation <: CollocationMethod
    h::Int
    no::Int
    f_threads::Bool
    h_threads::Bool
    function TrapezoidalCollocation(h::Int=0; f_threads=false, h_threads=false)
        if !(h == 0 || h == 1)
            throw(ArgumentError("h argument must be 0 or 1 for TrapezoidalCollocation."))
        end
        no = 2 # 2 collocation points per intervals for trapezoidal rule
        return new(h, no, f_threads, h_threads)
    end
end


@doc raw"""
    OrthogonalCollocation(
        h::Int=0, no::Int=3; f_threads=false, h_threads=false, roots=:gaussradau
    )

Construct an orthogonal collocation [`TranscriptionMethod`](@ref) with `h`th order hold.

Also known as pseudo-spectral method. It supports continuous-time [`NonLinModel`](@ref)
and [`NonLinModelDAE`](@ref). See [`SingleShooting`](@ref) for details on `h` arguments. The
`no` argument is the number of collocation points ``n_o``. The decision variable of
[`PredictiveController`](@ref) with [`NonLinModel`](@ref) is similar to [`MultipleShooting`](@ref),
but it also includes the collocation points:
```math
\mathbf{Z} = \begin{bmatrix} \mathbf{ΔU} \\ \mathbf{X̂_0} \\ \mathbf{K̄} \end{bmatrix}
```
where ``\mathbf{K̄}`` encompasses all the intermediate stages of the deterministic states
(the first `nx` elements of ``\mathbf{x̂}``):
```math
\mathbf{K̄} = \begin{bmatrix}
    \mathbf{k̄}(k+0)                                                 \\
    \mathbf{k̄}(k+1)                                                 \\
    \vdots                                                          \\
    \mathbf{k̄}(k+H_p-1)                                             \end{bmatrix}  
\quad \text{and} \quad
\mathbf{k̄}(k+j) = \begin{bmatrix}
    \mathbf{k}_1(k+j)                                               \\
    \mathbf{k}_2(k+j)                                               \\
    \vdots                                                          \\
    \mathbf{k}_{n_o}(k+j)                                           \end{bmatrix}
```
The `roots` keyword argument is either `:gaussradau` or `:gausslegendre`, for Gauss-Radau or
Gauss-Legendre quadrature, respectively. See [`MultipleShooting`](@ref) docstring for info
on `f_threads` and `h_threads` keywords. This transcription computes the predictions by
enforcing the collocation and continuity constraints at the collocationc points. It is
efficient for highly stiff systems, but generally more expensive than the other methods for
non-stiff systems. See Extended Help for details and the transcription of
[`MovingHorizonEstimator`](@ref) objects and [`NonLinModelDAE`](@ref).

!!! warning
    Except if you construct your MPC with a [`MovingHorizonEstimator`](@ref) based on a
    `OrthogonalCollocation` transcription, the built-in [`StateEstimator`](@ref) will still
    use the `solver` provided at the construction of the [`NonLinModel`](@ref) to estimate
    the plant states, not orthogonal collocation.

Sparse optimizers like `Ipopt` and sparse Jacobian computations are highly recommended for
this transcription method (sparser formulation than [`MultipleShooting`](@ref)).

# Extended Help
!!! details "Extended Help"
    For [`MovingHorizonEstimator`](@ref) based on [`NonLinModel`](@ref), the decision
    variable is (excluding slack `ε`):
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{x̂_0}(k-N_k+p)                                       \\ 
        \mathbf{X̂_0}                                                \\         
        \mathbf{0_x̂}                                                \\
        \mathbf{K̄}                                                  \\         
        \mathbf{0_k̄}                                                \\ 
        \mathbf{Ŵ}                                                  \\
        \mathbf{0_ŵ}                                                \end{bmatrix}
    \quad \text{and} \quad
    \mathbf{K̄} = \begin{bmatrix}
        \mathbf{k̄}(k-N_k+p+0)                                       \\
        \mathbf{k̄}(k-N_k+p+1)                                       \\
        \vdots                                                      \\
        \mathbf{k̄}(k+p-1)                                           \end{bmatrix}
    ```
    The text above defines ``\mathbf{k̄}``. The Extended Help of [`SingleShooting`](@ref) and
    [`MultipleShooting`](@ref) introduces all the other variables.
    
    The case of [`NonLinModelDAE`](@ref) requires the introduction the vector with the 
    algebraic variables at the collocation points:
    ```math
    \mathbf{ā}(k+j) = \begin{bmatrix}
        \mathbf{a}_1(k+j)                                           \\
        \mathbf{a}_2(k+j)                                           \\
        \vdots                                                      \\
        \mathbf{a}_{n_o}(k+j)                                       \end{bmatrix}
    ```
    Although not strictly needed, the current algebraic variable at the *right limit* 
    ``\mathbf{a^+}(k+0)`` is included in the decision vector for open-loop simulations of
    [`NonLinModelDAE`](@ref):
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{x_0}(k+1)                                           \\ 
        \mathbf{a^+}(k+0)                                           \\
        \mathbf{k̄}(k+0)                                             \\
        \mathbf{ā}(k+0)                                             \end{bmatrix}
    ```
    Introducing the *left limit* of the algebraic variables ``\mathbf{â_0}`` (to support
    zero-order hold inputs), the decision vector for [`NonLinMPC`](@ref) based on 
    [`NonLinModelDAE`](@ref) is:
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{ΔU}                                                 \\
        \mathbf{X̂_0}                                                \\
        \mathbf{Â_0}                                                \\
        \mathbf{K̄}                                                  \\
        \mathbf{Ā}                                                  \end{bmatrix}
    , \:
    \mathbf{Â_0} = \begin{bmatrix}
        \mathbf{â_0}(k+1)                                           \\
        \mathbf{â_0}(k+2)                                           \\
        \vdots                                                      \\
        \mathbf{â_0}(k+H_p)                                         \end{bmatrix}
    \: \text{and} \:
    \mathbf{Ā} = \begin{bmatrix}
        \mathbf{ā}(k+0)                                             \\
        \mathbf{ā}(k+1)                                             \\
        \vdots                                                      \\
        \mathbf{ā}(k+H_p-1)                                         \end{bmatrix}
    ```
    and, for [`MovingHorizonEstimator`](@ref) with [`NonLinModelDAE`](@ref):
    ```math
    \mathbf{Z} = \begin{bmatrix} 
        \mathbf{x̂_0}(k-N_k+p)                                       \\  
        \mathbf{X̂_0}                                                \\         
        \mathbf{0_x̂}                                                \\
        \mathbf{â_0}(k-N_k+p)                                       \\
        \mathbf{Â_0}                                                \\
        \mathbf{0_â}                                                \\
        \mathbf{K̄}                                                  \\
        \mathbf{0_k̄}                                                \\
        \mathbf{Ā}                                                  \\
        \mathbf{0_ā}                                                \\ 
        \mathbf{Ŵ}                                                  \\
        \mathbf{0_ŵ}                                                \end{bmatrix}
    , \;
    \mathbf{Â_0} = \begin{bmatrix}
        \mathbf{â_0}(k-N_k+p+1)                                     \\
        \mathbf{â_0}(k-N_k+p+2)                                     \\
        \vdots                                                      \\
        \mathbf{â_0}(k+p)                                           \end{bmatrix}
    \: \text{and} \:
    \mathbf{Ā} = \begin{bmatrix}
        \mathbf{ā}(k-N_k+p+0)                                       \\
        \mathbf{ā}(k-N_k+p+1)                                       \\
        \vdots                                                      \\
        \mathbf{ā}(k+p-1)                                           \end{bmatrix}
    ```
    All the ``\mathbf{0_{(•)}}`` are vectors with zeros for the unused decision variables at
    the beginning in the [`MovingHorizonEstimator`](@ref) (``N_k < H_e``). The predicted
    outputs are computed from the *left limit* values ``\mathbf{â_0}``, while the variables
    in the ``\mathbf{Ā}`` vector are for the the `fq!` function. The ``\mathbf{Â_0}`` vector
    must be explicitly included in the decision variables since the output function `h!` is
    evaluated at different locations than the collocation points, in general.
    
    More precisely, the outputs are at the sampling instants, while the collocation points
    are at the roots of orthogonal polynomials, which is "optimal" for approximating the
    state trajectories with polynomials of degree ``n_o``. The method then enforces the
    system dynamics at these points. The Gauss-Legendre scheme is more accurate than
    Gauss-Radau but only A-stable, while the latter being L-stable. See [`init_orthocolloc`](@ref),
    [`con_nonlinprogeq!`](@ref) and [`con_nonlinprogeq_mhe!`](@ref) for more details.

    As explained in the Extended Help of [`TrapezoidalCollocation`](@ref), the stochastic
    states are left out of the ``\mathbf{K̄}`` vector to reduce the dimensions, and also
    because collocation methods require continuous-time dynamics and the stochastic model is
    discrete.
"""
struct OrthogonalCollocation <: CollocationMethod
    h::Int
    no::Int
    f_threads::Bool
    h_threads::Bool
    τ::Vector{COLLOCATION_NODE_TYPE}
    τendIsNotOne::Bool
    function OrthogonalCollocation(
        h::Int=0, no::Int=3; f_threads=false, h_threads=false, roots=:gaussradau
    )
        if !(h == 0 || h == 1)
            throw(ArgumentError("h argument must be 0 or 1 for OrthogonalCollocation."))
        end
        if roots==:gaussradau            
            x, _ = FastGaussQuadrature.gaussradau(COLLOCATION_NODE_TYPE, no)
            # we reverse the nodes to include the τ=1.0 node:
            τ = (reverse(-x) .+ 1) ./ 2
        elseif roots==:gausslegendre
            x, _ = FastGaussQuadrature.gausslegendre(COLLOCATION_NODE_TYPE, no)
            # converting [-1, 1] to [0, 1] (see 
            # https://en.wikipedia.org/wiki/Gaussian_quadrature#Change_of_interval):
            τ = (x .+ 1) ./ 2
        else
            throw(ArgumentError("roots argument must be :gaussradau or :gausslegendre."))
        end
        τendIsNotOne = (τ[end] < 1)
        return new(h, no, f_threads, h_threads, τ, τendIsNotOne)
    end
end

@doc raw"""
    init_orthocolloc(NT, transcription::OrthogonalCollocation, nx, Ts) -> Mo, Co, λo

Init the differentiation and continuity matrices for [`OrthogonalCollocation`](@ref).

Introducing ``τ_i``, the ``i``th root of the orthogonal polynomial normalized to the
interval ``[0, 1]`` with ``τ_0=0``, the trajectories for each state are approximated by a
distinct polynomial of degree ``n_o``. The differentiation matrix ``\mathbf{M_o}``, the
continuity matrix ``\mathbf{C_o}`` and the continuity coefficient ``λ_o`` are pre-computed
with the identity matrix ``\mathbf{I}`` of size `(nx, nx)` and:
```math
\begin{aligned}
\mathbf{P_o} &=                                                                               \begin{bmatrix}
    τ_1^1 \mathbf{I}       & τ_1^2 \mathbf{I}       & \cdots & τ_1^{n_o} \mathbf{I}           \\
    τ_2^1 \mathbf{I}       & τ_2^2 \mathbf{I}       & \cdots & τ_2^{n_o} \mathbf{I}           \\
    \vdots                 & \vdots                 & \ddots & \vdots                         \\
    τ_{n_o}^1 \mathbf{I}   & τ_{n_o}^2 \mathbf{I}   & \cdots & τ_{n_o}^{n_o} \mathbf{I}       \end{bmatrix} \\
\mathbf{Ṗ_o} &=                                                                               \begin{bmatrix}
    τ_1^0 \mathbf{I}       & 2τ_1^1 \mathbf{I}      & \cdots & n_o τ_1^{n_o-1} \mathbf{I}     \\
    τ_2^0 \mathbf{I}       & 2τ_2^1 \mathbf{I}      & \cdots & n_o τ_2^{n_o-1} \mathbf{I}     \\
    \vdots                 & \vdots                 & \ddots & \vdots                         \\
    τ_{n_o}^0 \mathbf{I} & 2τ_{n_o}^1 \mathbf{I} & \cdots & n_o τ_{n_o}^{n_o-1} \mathbf{I}    \end{bmatrix} \\
\mathbf{M_o} &= \frac{1}{T_s} \mathbf{Ṗ_o} \mathbf{P_o}^{-1}                                  \\
\mathbf{C_o} &=                                                                               \begin{bmatrix}
    L_1(1) \mathbf{I}      & L_2(1) \mathbf{I}      & \cdots & L_{n_o}(1) \mathbf{I}          \end{bmatrix} \\
        λ_o  &= L_0(1)                                                                        
\end{aligned}
```
where ``T_s`` is the sampling time `Ts`, ``\mathbf{P_o}`` is a matrix to evaluate the
polynomial values w/o the coefficients and Y-intercept, and ``\mathbf{Ṗ_o}``, to evaluate 
its derivatives. The Lagrange polynomial ``L_j(τ)`` bases are defined as:
```math
L_j(τ) = \prod_{i=0, i≠j}^{n_o} \frac{τ - τ_i}{τ_j - τ_i}
```

The ``\mathbf{M_o}`` matrix is used in the nonlinear collocation constraints. The defects
between the deterministic state derivative for the ``n_o`` collocation points and the model
dynamics at the discrete time ``k`` are given by:
```math
\begin{aligned}
\mathbf{ŝ_k}(k)                                                              
    &= \mathbf{M_o} \begin{bmatrix}                                          
        \mathbf{k}_1(k)     - \mathbf{x̂_d}(k)                                                \\
        \mathbf{k}_2(k)     - \mathbf{x̂_d}(k)                                                \\
        \vdots                                                                               \\
        \mathbf{k}_{n_o}(k) - \mathbf{x̂_d}(k)                                                \end{bmatrix}                                                                                   
    - \begin{bmatrix}
        \mathbf{k̇}_1(k)                                                                      \\
        \mathbf{k̇}_2(k)                                                                      \\
        \vdots                                                                               \\
        \mathbf{k̇}_{n_o}(k)                                                                  \end{bmatrix} \\
    &= \mathbf{0}
\end{aligned}
```
knowing that the ``\mathbf{k}_i(k)`` vectors are directly extracted from the decision
variables in `Z̃`. The ``\mathbf{x̂_d}(k)`` vector is the estimated deterministic state at the
beginning of the interval ``τ_0=0``, and is also extracted from `Z̃`. The ``\mathbf{k̇}_i``
derivatives for the ``i``th collocation point are computed from the continuous-time function
[`fq_dae!`](@ref) and:
```math
\mathbf{k̇}_i(k) =  \mathbf{f}\Big(\mathbf{k}_i(k), \mathbf{a}_i(k), \mathbf{û}_i(k), \mathbf{d}_i(k), \mathbf{p}\Big)
```
The residuals of [`NonLinModelDAE`](@ref) at the collocation points are nonlinear equality
constraints:
```math
\begin{aligned}
\mathbf{q}_i(k) &= \mathbf{q}\Big(\mathbf{k}_i(k), \mathbf{a}_i(k), \mathbf{û}_i(k), \mathbf{d}_i(k), \mathbf{p}\Big) \\
                &= \mathbf{0}
\end{aligned}
```
Based on the normalized time ``τ_i`` and the hold order `transcription.h`, the inputs and
disturbances are either piecewise constant or linear:
```math
\begin{aligned}
\mathbf{û}_i(k) &=                                                                           \begin{cases}
                    \mathbf{û_0}(k)                                  &  h = 0                \\
                    (1-τ_i)\mathbf{û_0}(k) + τ_i\mathbf{û_0}(k+1)    &  h = 1                \end{cases} \\
\mathbf{d}_i(k) &=  (1-τ_i)\mathbf{d_0}(k) + τ_i\mathbf{d_0}(k+1)                      
\end{aligned}
```
The disturbed input ``\mathbf{û_0}`` is defined in [`f̂!`](@ref).

The defects of the deterministic states ``\mathbf{x̂_d}`` for the continuity constraints are
in fact linear equality constraints:
```math
\begin{aligned}
\mathbf{ŝ_c}(k+1) 
    &= \mathbf{C_o} \begin{bmatrix}                                          
        \mathbf{k}_1(k)                                                                         \\
        \mathbf{k}_2(k)                                                                         \\
        \vdots                                                                                  \\
        \mathbf{k}_{n_o}(k)                                                                     \end{bmatrix}
    + λ_o \mathbf{x̂_d}(k) + \mathbf{ŵ_d}(k) - \mathbf{x̂_d}(k+1)                                 \\
    &= \mathbf{0}
\end{aligned}
```
This is a purely linear equation since the ``\mathbf{k}_i``, ``\mathbf{x̂_d}`` and 
``\mathbf{ŵ_d}`` vectors are all extracted from the decision variables in `Z̃`. The estimated
process noises of the deterministic states ``\mathbf{ŵ_d}(k) = \mathbf{0}`` for [`NonLinMPC`](@ref) 
objects (only used for [`MovingHorizonEstimator`](@ref)). Note that handling the estimated 
process noise in the continuity constraint implicitly assumes that it's a discrete
stochastic process (like all the other [`StateEstimator`](@ref) types in this package).
"""
function init_orthocolloc(NT, transcription::OrthogonalCollocation, nx, Ts)
    no = transcription.no
    τ = transcription.τ
    Po = Matrix{NT}(undef, nx*no, nx*no) # polynomial matrix (w/o the Y-intercept term)
    Ṗo = Matrix{NT}(undef, nx*no, nx*no) # polynomial derivative matrix
    I_nx = I(nx)
    for j=1:no, i=1:no
        iRows = (1:nx) .+ nx*(i-1)
        iCols = (1:nx) .+ nx*(j-1)
        Po[iRows, iCols] = (τ[i]^j)*I_nx
        Ṗo[iRows, iCols] = (j*τ[i]^(j-1))*I_nx
    end
    Mo = sparse((Ṗo/Po)/Ts)
    Co = Matrix{NT}(undef, nx, nx*no)
    for j=1:no
        iCols = (1:nx) .+ nx*(j-1)
        Co[:, iCols] = lagrange_end(j, transcription)*I_nx
    end
    Co = sparse(Co)
    λo = lagrange_end(0, transcription)
    return Mo, Co, λo
end

"""
    init_orthocolloc(NT, transcription::TranscriptionMethod, _ , _ )

Return empty sparse matrices and `NaN` value for other [`TranscriptionMethod`](@ref) types.
"""
init_orthocolloc(NT,::TranscriptionMethod,_,_) = spzeros(NT,0,0), spzeros(NT,0,0), NT(NaN)

"Evaluate the Lagrange basis polynomial ``L_j`` at `τ=1`."
function lagrange_end(j, transcription::OrthogonalCollocation)
    τ_val = 1
    τ_values = [0; transcription.τ] # including the τ=0 node for the Lagrange polynomials
    j_index = j + 1 # because of the τ=0 node
    τj = τ_values[j_index]
    Lj = 1
    for i in eachindex(τ_values)
        i == j_index && continue
        τi = τ_values[i]
        Lj *= (τ_val - τi)/(τj - τi)
    end
    return Lj
end

default_jacobian(::SingleShooting)      = DEFAULT_JACDENSE
default_jacobian(::TranscriptionMethod) = DEFAULT_JACSPARSE

transcription_str(transription::TranscriptionMethod) = string(nameof(typeof(transription)))
function transcription_str(transription::OrthogonalCollocation)
    return "$(nameof(typeof(transription))) ($(transription.no) collocation points)"
end