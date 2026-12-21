struct LinModel{NT<:Real} <: SimModelODE{NT}
    A   ::Matrix{NT}
    Bu  ::Matrix{NT}
    C   ::Matrix{NT}
    Bd  ::Matrix{NT}
    Dd  ::Matrix{NT}
    x0::Vector{NT}
    p ::Nothing
    Ts::NT
    t::Vector{NT}
    nu::Int
    nx::Int
    ny::Int
    nd::Int
    nk̄::Int
    uop::Vector{NT}
    yop::Vector{NT}
    dop::Vector{NT}
    xop::Vector{NT}
    fop::Vector{NT}
    uname::Vector{String}
    yname::Vector{String}
    dname::Vector{String}
    xname::Vector{String}
    unit::String
    xs_0::Vector{NT}
    buffer::SimModelBuffer{NT}
    function LinModel{NT}(A, Bu, C, Bd, Dd, Ts, unit="s") where {NT<:Real}
        A, Bu = to_mat(A, 1, 1), to_mat(Bu, 1, 1)
        nu, nx = size(Bu, 2), size(A, 2)
        (C == I) && (C = Matrix{NT}(I, nx, nx))
        C = to_mat(C, 1, 1)
        ny = size(C, 1)
        Bd = to_mat(Bd, nx, Bd ≠ 0)
        nd = size(Bd, 2)
        Dd = to_mat(Dd, ny, nd)
        size(A)  == (nx,nx) || error("A size must be $((nx,nx))")
        size(Bu) == (nx,nu) || error("Bu size must be $((nx,nu))")
        size(C)  == (ny,nx) || error("C size must be $((ny,nx))")
        size(Bd) == (nx,nd) || error("Bd size must be $((nx,nd))")
        size(Dd) == (ny,nd) || error("Dd size must be $((ny,nd))")
        p = nothing # the parameter field p is not used for LinModel
        Ts > 0 || error("Sampling time Ts must be positive")
        uop = zeros(NT, nu)
        yop = zeros(NT, ny)
        dop = zeros(NT, nd)
        xop = zeros(NT, nx)
        fop = zeros(NT, nx)
        xs_0 = zeros(NT, nx)
        uname = ["\$u_{$i}\$" for i in 1:nu]
        yname = ["\$y_{$i}\$" for i in 1:ny]
        dname = ["\$d_{$i}\$" for i in 1:nd]
        xname = ["\$x_{$i}\$" for i in 1:nx]
        x0 = zeros(NT, nx)
        t  = zeros(NT, 1)
        nk̄ = 0 # not used for LinModel
        buffer = SimModelBuffer{NT}(nu, nx, ny, nd)
        return new{NT}(
            A, Bu, C, Bd, Dd, 
            x0,
            p,
            Ts, t,
            nu, nx, ny, nd, nk̄,
            uop, yop, dop, xop, fop,
            uname, yname, dname, xname,
            unit,
            xs_0,
            buffer
        )
    end
end

@doc raw"""
    LinModel(sys::StateSpace[, Ts]; i_u=1:size(sys,2), i_d=Int[], unit="s")

Construct a linear model from state-space model `sys` with sampling time `Ts`.

The system `sys` can be continuous or discrete-time (`Ts` can be omitted for the latter).
For continuous dynamics, its state-space equations are (discrete case in Extended Help):
```math
\begin{aligned}
    \mathbf{ẋ}(t) &= \mathbf{A x}(t) + \mathbf{B s}(t) \\
    \mathbf{y}(t) &= \mathbf{C x}(t) + \mathbf{D s}(t)
\end{aligned}
```
with the state ``\mathbf{x}`` and output ``\mathbf{y}`` vectors. The ``\mathbf{s}`` vector 
comprises the manipulated inputs ``\mathbf{u}`` and measured disturbances ``\mathbf{d}``, 
in any order. The keyword argument `i_u` provides the indices of ``\mathbf{s}`` that are
manipulated, and `i_d`, the measured disturbances. The string `unit` sets the x-label suffix
in the plots (no underlying time data conversion). The constructor automatically discretizes
continuous systems, resamples discrete ones if `Ts ≠ sys.Ts`, computes a new balancing and
minimal state-space realization and separates the ``\mathbf{s}`` terms in two parts (details
in Extended Help). The rest of the documentation assumes discrete models since all systems
end up in this form.

See also [`ss`](@extref ControlSystemsBase.ss)

# Examples
```jldoctest
julia> model1 = LinModel(ss(-0.1, 1.0, 1.0, 0), 2.0) # continuous-time StateSpace
LinModel with a sample time Ts = 2.0 s:
└ dimensions:
  ├ 1 manipulated inputs u
  ├ 1 states x
  ├ 1 outputs y
  └ 0 measured disturbances d

julia> model2 = LinModel(ss(0.4, 0.2, 0.3, 0, 0.1)) # discrete-time StateSpace
LinModel with a sample time Ts = 0.1 s:
└ dimensions:
  ├ 1 manipulated inputs u
  ├ 1 states x
  ├ 1 outputs y
  └ 0 measured disturbances d
```

# Extended Help
!!! details "Extended Help"
    The state-space equations are similar if `sys` is discrete-time:
    ```math
    \begin{aligned}
        \mathbf{x}(k+1) &=  \mathbf{A x}(k) + \mathbf{B s}(k) \\
        \mathbf{y}(k)   &=  \mathbf{C x}(k) + \mathbf{D s}(k)
    \end{aligned}
    ```
    Continuous dynamics are internally discretized using [`c2d`](@extref ControlSystemsBase.c2d)
    and `:zoh` for manipulated inputs, and `:foh`, for measured disturbances. Lastly, if
    `sys` is discrete and the provided argument `Ts ≠ sys.Ts`, the system is resampled by
    using the aforementioned discretization methods.

    Note that the constructor transforms the system to its minimal and balancing realization
    using [`minreal`](@extref ControlSystemsBase.minreal) for controllability/observability.
    As a consequence, the final state-space representation will be presumably different from
    the one provided in `sys`. It is also converted into a more practical form:
    ```math
    \begin{aligned}
        \mathbf{x}(k+1) &=  \mathbf{A x}(k) + \mathbf{B_u u}(k) + \mathbf{B_d d}(k) \\
        \mathbf{y}(k)   &=  \mathbf{C x}(k) + \mathbf{D_d d}(k)
    \end{aligned}
    ```
    Use the syntax [`LinModel{NT}(A, Bu, C, Bd, Dd, Ts, unit)`](@ref) to force a specific
    state-space representation. 
    
    It is assumed that ``\mathbf{D_u=0}`` (or `sys` is strictly proper) since otherwise the
    resulting discrete controller would be acausal in its implementation (≠ mathematical
    causality). Indeed, at each sampling instant ``k``, the predictive controller will:
    
    1. sample an output ``\mathbf{y}(k)`` from the plant
    2. computes an action ``\mathbf{u}(k)`` and 
    3. apply the action on the plant. 
    
    There is a causality paradox if ``\mathbf{u}(k)`` impacts ``\mathbf{y}(k)`` even before
    computing it.
"""
function LinModel(
    sys::StateSpace{E, NT},
    Ts::Union{Real,Nothing} = nothing;
    i_u::AbstractVector{Int} = 1:size(sys,2),
    i_d::AbstractVector{Int} = Int[],
    unit="s"
) where {E, NT<:Real}
    if !isempty(i_d)
        # common indexes in i_u and i_d are interpreted as measured disturbances d :
        i_u = collect(i_u);
        map(i -> deleteat!(i_u, i_u .== i), i_d);
    end
    if length(unique(i_u)) ≠ length(i_u)
        error("Manipulated input indices i_u should contains valid and unique indices")
    end
    if length(unique(i_d)) ≠ length(i_d)
        error("Measured disturbances indices i_d should contains valid and unique indices")
    end
    sysu = sminreal(sys[:,i_u]) # remove states associated to measured disturbances d
    sysd = sminreal(sys[:,i_d]) # remove states associated to manipulates inputs u
    if !iszero(sysu.D)
        error("LinModel only supports strictly proper systems (state-space matrix D must "*
              "be 0 for columns associated to manipulated inputs u)")
    end
    if iscontinuous(sys)
        isnothing(Ts) && error("Sample time Ts must be specified if sys is continuous")
        # manipulated inputs : zero-order hold discretization 
        sysu_dis = c2d(sysu,Ts, :zoh)
        # measured disturbances : first-order hold (continuous signals with ADCs)
        sysd_dis = c2d(sysd,Ts, :foh)
    else
        if !isnothing(Ts) && !(Ts ≈ sys.Ts)
            @info "LinModel: resampling linear model from Ts = $(sys.Ts) to $Ts s..."
            sysu = d2c(sysu, :zoh)
            sysd = d2c(sysd, :foh)
            sysu_dis = c2d(sysu, Ts, :zoh)
            sysd_dis = c2d(sysd, Ts, :foh)
        else
            Ts = sys.Ts
            sysu_dis = sysu
            sysd_dis = sysd
        end     
    end
    # minreal to merge common poles if possible and ensure controllability/observability:
    sys_dis = minreal([sysu_dis sysd_dis])
    nu  = length(i_u)
    A   = sys_dis.A
    Bu  = sys_dis.B[:,1:nu]
    Bd  = sys_dis.B[:,nu+1:end]
    C   = sys_dis.C
    Dd  = sys_dis.D[:,nu+1:end]
    return LinModel{NT}(A, Bu, C, Bd, Dd, Ts, unit)
end


@doc raw"""
    LinModel(sys::TransferFunction[, Ts]; i_u=1:size(sys,2), i_d=Int[], unit="s")

Convert to minimal realization state-space when `sys` is a transfer function.

`sys` is equal to ``\frac{\mathbf{y}(s)}{\mathbf{s}(s)}`` for continuous-time, and 
``\frac{\mathbf{y}(z)}{\mathbf{s}(z)}``, for discrete-time.

See also [`tf`](@extref ControlSystemsBase.tf)

# Examples
```jldoctest
julia> model = LinModel([tf(3, [30, 1]) tf(-2, [5, 1])], 0.5, i_d=[2])
LinModel with a sample time Ts = 0.5 s:
└ dimensions:
  ├ 1 manipulated inputs u
  ├ 2 states x
  ├ 1 outputs y
  └ 1 measured disturbances d
```
"""
function LinModel(sys::TransferFunction, Ts::Union{Real,Nothing} = nothing; kwargs...) 
    sys_min = ss(sys)
    return LinModel(sys_min, Ts; kwargs...) # minreal is called inside this constructor
end


"""
    LinModel(sys::DelayLtiSystem, Ts; i_u=1:size(sys,2), i_d=Int[], unit="s")

Discretize with zero-order hold when `sys` is a continuous system with delays.

The delays must be multiples of the sample time `Ts`.
"""
function LinModel(sys::DelayLtiSystem, Ts::Real; kwargs...)
    sys_dis = c2d(sys, Ts, :zoh) # c2d only supports :zoh for DelayLtiSystem
    return LinModel(sys_dis, Ts; kwargs...)
end

@doc raw"""
    LinModel{NT}(A, Bu, C, Bd, Dd, Ts, unit="s")

Construct the model from the discrete state-space matrices `A, Bu, C, Bd, Dd` directly.

See [`LinModel(::StateSpace)`](@ref) Extended Help for the meaning of the matrices. The
arguments `Bd` and `Dd` can be the scalar `0` if there is no measured disturbance. This
syntax do not modify the state-space representation provided in argument (`minreal` is not
called). Care must be taken to ensure that the model is controllable and observable. The 
optional parameter `NT` explicitly set the number type of vectors (default to `Float64`).
"""
LinModel{NT}(A, Bu, C, Bd, Dd, Ts, unit) where NT<:Real
LinModel(A, Bu, C, Bd, Dd, Ts, unit="s") = LinModel{Float64}(A, Bu, C, Bd, Dd, Ts, unit)

"""
    LinModel(model::SimModel; x=model.x0+model.xop, u=model.uop, d=model.dop)

Call [`linearize(model; x, u, d)`](@ref) and return the resulting linear model.
"""
LinModel(model::SimModel; kwargs...) = linearize(model; kwargs...)

function validate_transcription(::LinModel, ::CollocationMethod)
    throw(ArgumentError("Collocation methods are not supported for LinModel."))
    return nothing
end

@doc raw"""
    initstate_core!(model::LinModel, u0, d0)

Set `model.x0` to `u0` and `d0` steady-state if `model` is a [`LinModel`](@ref).

Following [`setop!`](@ref) notation, the method evaluates the equilibrium from:
```math
    \mathbf{x_0} = \mathbf{(I - A)^{-1}(B_u u_0 + B_d d_0 + f_{op} - x_{op})}
```
with constant manipulated inputs ``\mathbf{u_0 = u - u_{op}}`` and measured
disturbances ``\mathbf{d_0 = d - d_{op}}``. The Moore-Penrose pseudo-inverse computes 
``\mathbf{(I - A)^{-1}}`` to support integrating `model` (integrator states will be 0).
"""
function initstate_core!(model::LinModel, u0, d0)
    x_tmp = model.buffer.x
    x_tmp .= model.fop .- model.xop
    mul!(x_tmp, model.Bu, u0, 1, 1)
    mul!(x_tmp, model.Bd, d0, 1, 1)
    M = I - model.A
    rtol = sqrt(eps(real(float(oneunit(eltype(M)))))) # pinv docstring recommendation
    model.x0 .= pinv(M; rtol)*x_tmp
    return nothing
end

"""
    f!(x0next, _ , _ , _ , model::LinModel, x0, u0, d0 , _ , _ ) -> nothing

Evaluate `x0next = A*x0 + Bu*u0 + Bd*d0` in-place when `model` is a [`LinModel`](@ref).
"""
function f!(x0next, _ , _ , _ , model::LinModel, x0, u0, d0 , _ , _ )
    mul!(x0next, model.A,  x0)
    mul!(x0next, model.Bu, u0, 1, 1)
    mul!(x0next, model.Bd, d0, 1, 1)
    return nothing
end


"""
    h!(y0, model::LinModel, x0, d0) -> nothing

Evaluate `y0 = C*x0 + Dd*d0` in-place when `model` is a [`LinModel`](@ref).
"""
function h!(y0, model::LinModel, x0, d0)
    mul!(y0, model.C,  x0)
    mul!(y0, model.Dd, d0, 1, 1)
    return nothing
end