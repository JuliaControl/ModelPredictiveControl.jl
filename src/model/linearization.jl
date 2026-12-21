"""
    get_linearization_func(
        NT, f!, h!, Ts, nu, nx, ny, nd, ns, p, solver, backend
    ) -> linfunc!

Return `linfunc!` function that computes Jacobians of `f!` and `h!` functions.

The linearization function for ordinary differential equation (DAE) systems compute the 
Jacobians of the discrete-time system. The function has the following signature: 
```
    linfunc!(xnext, y, A, Bu, C, Bd, Dd, backend, x, u, d, cst_x, cst_u, cst_d) -> nothing
```
and it should modifies in-place all the arguments before `backend`. The `backend` argument
is an `AbstractADType` object from `DifferentiationInterface`. The `cst_x`, `cst_u` and 
`cst_d` are `DifferentiationInterface.Constant` objects with the linearization points.
"""
function get_linearization_func(
    NT, f!::F, h!::H, Ts, nu, nx, ny, nd, p, solver, backend
) where {F<:Function, H<:Function}
    function f_x!(xnext, x, u, d, k̄, ui, di)
        return solver_f!(xnext, k̄, ui, di, f!, Ts, solver, x, u, d, u, d, p) # ZOH only
    end
    function f_u!(xnext, u, x, d, k̄, ui, di)
        return solver_f!(xnext, k̄, ui, di, f!, Ts, solver, x, u, d, u, d, p) # ZOH only
    end
    function f_d!(xnext, d, x, u, k̄, ui, di)
        return solver_f!(xnext, k̄, ui, di, f!, Ts, solver, x, u, d, u, d, p) # ZOH only
    end
    h_x!(y, x, d) = h!(y, x, d, p)
    h_d!(y, d, x) = h!(y, x, d, p)
    strict  = Val(true)
    xnext = zeros(NT, nx)
    y = zeros(NT, ny)
    x = zeros(NT, nx)
    u = zeros(NT, nu)
    d = zeros(NT, nd)
    k̄ = zeros(NT, nx*(solver.ni+1))
    ui, di = zeros(NT, nu), zeros(NT, nd)
    f_cache = (Cache(k̄), Cache(ui), Cache(di))
    cst_x = Constant(rand(NT, nx))
    cst_u = Constant(rand(NT, nu))
    cst_d = Constant(rand(NT, nd))
    A_prep  = prepare_jacobian(f_x!, xnext, backend, x, cst_u, cst_d, f_cache...; strict)
    Bu_prep = prepare_jacobian(f_u!, xnext, backend, u, cst_x, cst_d, f_cache...; strict)
    Bd_prep = prepare_jacobian(f_d!, xnext, backend, d, cst_x, cst_u, f_cache...; strict)
    C_prep  = prepare_jacobian(h_x!, y,     backend, x, cst_d                ; strict)
    Dd_prep = prepare_jacobian(h_d!, y,     backend, d, cst_x                ; strict)
    function linfunc!(xnext, y, A, Bu, C, Bd, Dd, backend, x, u, d, cst_x, cst_u, cst_d)
        # all the arguments before `backend` are mutated in this function
        jacobian!(f_x!, xnext, A,  A_prep,  backend, x, cst_u, cst_d, f_cache...)
        jacobian!(f_u!, xnext, Bu, Bu_prep, backend, u, cst_x, cst_d, f_cache...)
        jacobian!(h_x!, y,     C,  C_prep,  backend, x, cst_d)
        if nd > 0
            jacobian!(f_d!, xnext, Bd, Bd_prep, backend, d, cst_x, cst_u, f_cache...)
            jacobian!(h_d!, y,     Dd, Dd_prep, backend, d, cst_x)
        end
        return nothing
    end
    return linfunc!
end


"""
    get_dae_linearization_func(NT, fq!, h!, nx, na, nu, nd, ny, p, backend) -> linfunc!

Return `linfunc!` function that computes Jacobians of `fq!` and `h!` functions of DAEs.

The linearization function for differential-algebraic equation (DAE) systems compute the 
Jacobians of the continuous-time system. It has the following signature: 
```
    linfunc!(outputs_fq, outputs_h, ∇fq, ∇h, backend, args_fq, args_h) -> nothing
```
and it should modifies in-place all the arguments before `backend`. The `backend` argument
is an `AbstractADType` object from `DifferentiationInterface`.
"""
function get_dae_linearization_func(
    NT, fq!::FQ, h!::H, nx, na, nu, nd, ny, p, backend
) where {FQ<:Function, H<:Function}
    ix_fq = (1):(nx)
    ix_h  = (1):(nx)
    ia_fq = (nx + 1):(nx + na)
    ia_h  = (nx + 1):(nx + na)
    iu_fq = (nx + na + 1):(nx + na + nu)
    id_fq = (nx + na + nu + 1):(nx + na + nu + nd)
    id_h  = (nx + na + 1):(nx + na + nd)
    function fq_args!(outputs, args)
        arg_x, arg_a = @views args[ix_fq], args[ia_fq]
        arg_u, arg_d = @views args[iu_fq], args[id_fq]
        out_ẋ, out_q = @views outputs[ix_fq], outputs[ia_fq]
        fq!(out_ẋ, out_q, arg_x, arg_a, arg_u, arg_d, p)
        return nothing
    end
    function h_args!(outputs, args)
        arg_x, arg_a, arg_d = @views args[ix_h], args[ia_h], args[id_h]
        h!(outputs, arg_x, arg_a, arg_d, p)
        return nothing
    end
    strict = Val(true)
    outputs_fq, outputs_h = zeros(NT, nx + na), zeros(NT, ny)
    args_fq, args_h = zeros(NT, nx + na + nu + nd), zeros(NT, nx + na + nd)
    ∇fq, ∇h = zeros(NT, nx + na, nx + na + nu + nd), zeros(NT, ny, nx + na + nd)
    fq_prep = prepare_jacobian(fq_args!, outputs_fq, backend, args_fq; strict)
    h_prep = prepare_jacobian(h_args!, outputs_h, backend, args_h; strict)
    function linfunc!(outputs_fq, outputs_h, ∇fq, ∇h, backend, args_fq, args_h)
        jacobian!(fq_args!, outputs_fq, ∇fq, fq_prep, backend, args_fq)
        jacobian!(h_args!, outputs_h, ∇h, h_prep, backend, args_h)
        return nothing
    end
    return linfunc!
end

@doc raw"""
    linearize(model::SimModel; x=model.x0+model.xop, u=model.uop, d=model.dop) -> linmodel

Linearize `model` at the operating points `x`, `u`, `d` and return the [`LinModel`](@ref).

The arguments `x`, `u` and `d` are the linearization points for the state ``\mathbf{x}``,
manipulated input ``\mathbf{u}`` and measured disturbance ``\mathbf{d}``, respectively (not
necessarily an equilibrium, details in Extended Help). By default, [`ForwardDiff`](@extref ForwardDiff)
automatically computes the Jacobians of ``\mathbf{f}`` and ``\mathbf{h}`` functions. Modify
the `jacobian` keyword argument at the construction of `model` to swap the backend.

!!! warning
    See Extended Help if you get an error like:    
    `MethodError: no method matching (::var"##")(::Vector{ForwardDiff.Dual})`.

# Examples
```jldoctest
julia> model = NonLinModel((x,u,_,_)->x.^3+u, (x,_,_)->x, 5, 1, 1, 1, solver=nothing);

julia> linmodel = linearize(model, x=[10.0], u=[0.0]); 

julia> linmodel.A
1×1 Matrix{Float64}:
 300.0
```

# Extended Help
!!! details "Extended Help"
    Linearization of [`NonLinModel`](@ref) follows a discretization-then-linearization
    methodology. Its discrete state-space functions are:
    ```math
    \begin{aligned}
        \mathbf{x}(k+1) &= \mathbf{f}\Big(\mathbf{x}(k), \mathbf{u}(k), \mathbf{d}(k), \mathbf{p}\Big)  \\
        \mathbf{y}(k)   &= \mathbf{h}\Big(\mathbf{x}(k), \mathbf{d}(k), \mathbf{p}\Big)
    \end{aligned}
    ```
    Its linearization at the operating point ``\mathbf{x_{op}, u_{op}, d_{op}}`` is:
    ```math
    \begin{aligned}
        \mathbf{x_0}(k+1) &≈ \mathbf{A x_0}(k) + \mathbf{B_u u_0}(k) + \mathbf{B_d d_0}(k)  
                            + \mathbf{f(x_{op}, u_{op}, d_{op}, p)} - \mathbf{x_{op}}         \\
        \mathbf{y_0}(k)   &≈ \mathbf{C x_0}(k) + \mathbf{D_d d_0}(k) 
    \end{aligned}
    ```
    based on the deviation vectors ``\mathbf{x_0, u_0, d_0, y_0}`` introduced in [`setop!`](@ref)
    documentation, and the Jacobian matrices:
    ```math
    \begin{aligned}
        \mathbf{A}   &= \left. \frac{∂\mathbf{f(x, u, d, p)}}{∂\mathbf{x}} \right|_{\mathbf{x=x_{op},\, u=u_{op},\, d=d_{op}}} \\
        \mathbf{B_u} &= \left. \frac{∂\mathbf{f(x, u, d, p)}}{∂\mathbf{u}} \right|_{\mathbf{x=x_{op},\, u=u_{op},\, d=d_{op}}} \\
        \mathbf{B_d} &= \left. \frac{∂\mathbf{f(x, u, d, p)}}{∂\mathbf{d}} \right|_{\mathbf{x=x_{op},\, u=u_{op},\, d=d_{op}}} \\
        \mathbf{C}   &= \left. \frac{∂\mathbf{h(x, d, p)}}{∂\mathbf{x}}    \right|_{\mathbf{x=x_{op},\, d=d_{op}}}             \\
        \mathbf{D_d} &= \left. \frac{∂\mathbf{h(x, d, p)}}{∂\mathbf{d}}    \right|_{\mathbf{x=x_{op},\, d=d_{op}}}
    \end{aligned}
    ```
    Following [`setop!`](@ref) notation, we find:
    ```math
    \begin{aligned}
        \mathbf{f_{op}} &= \mathbf{f(x_{op}, u_{op}, d_{op}, p)} \\
        \mathbf{y_{op}} &= \mathbf{h(x_{op}, d_{op}, p)}
    \end{aligned}
    ```
    Notice that ``\mathbf{f_{op} - x_{op} = 0}`` if the point is an equilibrium. A zero-
    order hold discretizes all the inputs since otherwise it would be non-causal. The
    equations are similar if the nonlinear model has nonzero operating points.

    For [`NonLinModelDAE`](@ref), it follows a linearization-then-discretization strategy:

    1. Extract a consistent algebraic vector ``\mathbf{a}`` by solving ``\mathbf{0 = q(x,a,u,d,p)}`` 
    2. Linearize the continuous-time system by computing the Jacobians at the operating points
    3. Eliminate the algebraic equation with array division
    4. Discretize the systems using [`c2d`](@extref ControlSystemsBase.c2d) and `:zoh`

    This approach only works if the DAE is index-1 locally, because of the array division 
    (``\mathbf{\frac{∂q}{∂a}}`` is non-singular). This also generally differs from
    discretize-then-linearize, but is more efficient for DAEs since the algebraic equations
    is solved only once at the operating points.

    Automatic differentiation (AD) allows exact Jacobians. The `f`, `fq` and `h` functions
    must be compatible with this feature though. See [`JuMP` documentation](@extref JuMP Common-mistakes-when-writing-a-user-defined-operator)
    for common mistakes when writing these functions.
"""
function linearize(model::SimModel{NT}; kwargs...) where NT<:Real
    nu, nx, ny, nd = model.nu, model.nx, model.ny, model.nd
    A  = Matrix{NT}(undef, nx, nx)
    Bu = Matrix{NT}(undef, nx, nu) 
    C  = Matrix{NT}(undef, ny, nx)
    Bd = Matrix{NT}(undef, nx, nd)
    Dd = Matrix{NT}(undef, ny, nd)
    linmodel = LinModel{NT}(A, Bu, C, Bd, Dd, model.Ts, model.unit)
    linmodel.uname .= model.uname
    linmodel.xname .= model.xname
    linmodel.yname .= model.yname
    linmodel.dname .= model.dname
    return linearize!(linmodel, model; kwargs...)
end

"""
    linearize!(linmodel::LinModel, model::SimModelODE; <keyword arguments>) -> linmodel

Linearize `model` and store the result in `linmodel` (in-place).

The keyword arguments are identical to [`linearize`](@ref). The code is allocation-free if
`model` simulations does not allocate.

# Examples
```jldoctest
julia> model = NonLinModel((x,u,_,_)->x.^3+u, (x,_,_)->x, 5, 1, 1, 1, solver=nothing);

julia> linmodel = linearize(model, x=[10.0], u=[0.0]); linmodel.A
1×1 Matrix{Float64}:
 300.0

julia> linearize!(linmodel, model, x=[20.0], u=[0.0]); linmodel.A
1×1 Matrix{Float64}:
 1200.0
```
"""
function linearize!(
    linmodel::LinModel, model::SimModel; 
    x = (model.buffer.x .= model.x0 .+ model.xop), u = model.uop, d = model.dop
)
    nonlinmodel = model
    buffer = nonlinmodel.buffer
    # --- store xop, uop and dop operating points ---
    linmodel.xop .= x
    linmodel.uop .= u
    linmodel.dop .= d
    # --- remove the operating points of the nonlinear model (typically zeros) ---
    x0, u0, d0 = buffer.x, buffer.u, buffer.d
    x0 .= x .- nonlinmodel.xop
    u0 .= u .- nonlinmodel.uop
    d0 .= d .- nonlinmodel.dop
    # --- compute Jacobians, fop and yop operating points ---
    linearize_core!(linmodel, nonlinmodel, x0, u0, d0)
    # --- reset the state of the linear model ---
    linmodel.x0 .= 0 # state deviation vector is always x0 = 0 after a linearization
    return linmodel
end

"Compute Jacobians, `fop` and `yop` of `model` at the linearization point."
function linearize_core!(linmodel::LinModel, model::SimModelODE, x0, u0, d0)
    xnext, y = linmodel.buffer.x, linmodel.buffer.y
    # --- compute Jacobians ---
    A, Bu, C, Bd, Dd = linmodel.A, linmodel.Bu, linmodel.C, linmodel.Bd, linmodel.Dd
    cst_x = Constant(x0)
    cst_u = Constant(u0)
    cst_d = Constant(d0)
    backend = model.jacobian
    model.linfunc!(xnext, y, A, Bu, C, Bd, Dd, backend, x0, u0, d0, cst_x, cst_u, cst_d)
    # --- compute fop and yop operating points ---
    nonlinmodel, x0next, y0 = model, xnext, y
    k̄, ui, di  = nonlinmodel.buffer.k̄, nonlinmodel.buffer.ui, nonlinmodel.buffer.di
    f!(x0next, k̄, ui, di, nonlinmodel, x0, u0, d0, u0, d0) # ZOH only
    h!(y0, nonlinmodel, x0, d0)
    x0next .+= nonlinmodel.fop 
    y0     .+= nonlinmodel.yop
    linmodel.fop .= xnext   # xnext = f(x0,u0,d0) + fop - xop + xop = f(x0,u0,d0) + fop
    linmodel.yop .= y       # y     = h(x0,u0,d0) + yop
    return nothing
end

"Compute the same for DAEs, using array division and linear system discretization."
function linearize_core!(
    linmodel::LinModel{NT}, model::SimModelDAE, x0, u0, d0
) where {NT<:Real}
    nx, na, nu, nd, ny = model.nx, model.na, model.nu, model.nd, model.ny
    # --- root solving q(x,a,u,d,p) = 0 (consistent initial condition) ---
    if na > 0
        model.x0_optim .= x0
        model.u0_optim .= u0
        model.d0_optim .= d0
        a0var = model.optim_output[:a0var]
        a0 = solve!(model, model.optim_output, a0var, model.a0)
    else
        a0 = model.buffer.a
    end
    # --- linearization of the DAE model ---
    ẋ0, y0 = linmodel.buffer.x, linmodel.buffer.y
    q0 = model.buffer.a
    outputs_fq, args_fq = [ẋ0; q0], [x0; a0; u0; d0]
    outputs_h, args_h = y0, [x0; a0; d0]
    ∇fq, ∇h = zeros(NT, nx + na, nx + na + nu + nd), zeros(NT, ny, nx + na + nd)
    model.linfunc!(outputs_fq, outputs_h, ∇fq, ∇h, model.jacobian, args_fq, args_h)
    # --- continuous-time fop and yop operating points ---
    model.fq!(ẋ0, q0, x0, a0, u0, d0, model.p)
    ẋ0 .+= model.fop                    # continuous-time: ẋ0 = f(x0,a0,u0,d0) + fop                      
    model.h!(y0, x0, a0, d0, model.p)   # continuous-time: y0 = h(x0,a0,u0,d0)
    ẋ, y = ẋ0, y0                       # continuous-time: ẋ0 = ẋ
    y0 .+= model.yop                    # continuous-time: y  = y0 + yop
    # --- extracting the sub-matrices ---
    ∂f_∂x, ∂f_∂a, ∂f_∂d = zeros(NT, nx, nx), zeros(NT, nx, na), zeros(NT, nx, nd)
    ∂q_∂x, ∂q_∂a, ∂q_∂d = zeros(NT, na, nx), zeros(NT, na, na), zeros(NT, na, nd)
    ∂h_∂x, ∂h_∂a, ∂h_∂d = zeros(NT, ny, nx), zeros(NT, ny, na), zeros(NT, ny, nd)
    ∂f_∂u, ∂q_∂u        = zeros(NT, nx, nu), zeros(NT, na, nu)
    ix_fq = (1):(nx)
    ix_h  = (1):(nx)
    ia_fq = (nx + 1):(nx + na)
    ia_h  = (nx + 1):(nx + na)
    iu_fq = (nx + na + 1):(nx + na + nu)
    id_fq = (nx + na + nu + 1):(nx + na + nu + nd)
    id_h  = (nx + na + 1):(nx + na + nd)
    ∂f_∂x .= @views ∇fq[ix_fq, ix_fq]
    ∂f_∂a .= @views ∇fq[ix_fq, ia_fq]
    ∂f_∂u .= @views ∇fq[ix_fq, iu_fq]
    ∂f_∂d .= @views ∇fq[ix_fq, id_fq]
    ∂q_∂x .= @views ∇fq[ia_fq, ix_fq]
    ∂q_∂a .= @views ∇fq[ia_fq, ia_fq]
    ∂q_∂u .= @views ∇fq[ia_fq, iu_fq]
    ∂q_∂d .= @views ∇fq[ia_fq, id_fq]
    ∂h_∂x .= @views  ∇h[ix_h, ix_h]
    ∂h_∂a .= @views  ∇h[ix_h, ia_h]
    ∂h_∂d .= @views  ∇h[ix_h, id_h]
    # --- eliminating the algebraic equation ---
    A = zeros(NT, nx, nx)
    B = zeros(NT, nx, nu + nd + 1) # the last column is fop
    C = zeros(NT, ny, nx)
    D = zeros(NT, ny, nu + nd + 1) # the last column is not used
    Bu  = @views B[:, 1:nu]
    Bd  = @views B[:, (nu + 1):(nu + nd)]
    Dd  = @views D[:, (nu + 1):(nu + nd)]
    fop = @views B[:, end]
    ∂a_∂x = ∂q_∂a \ ∂q_∂x
    ∂a_∂u = ∂q_∂a \ ∂q_∂u
    ∂a_∂d = ∂q_∂a \ ∂q_∂d
    A   .= ∂f_∂x
    mul!(A,  ∂f_∂a, ∂a_∂x, -1, 1) # A  = ∂f_∂x - ∂f_∂a * ∂a_∂x
    Bu  .= ∂f_∂u
    mul!(Bu, ∂f_∂a, ∂a_∂u, -1, 1) # Bu = ∂f_∂u - ∂f_∂a * ∂a_∂u
    Bd  .= ∂f_∂d
    mul!(Bd, ∂f_∂a, ∂a_∂d, -1, 1) # Bd = ∂f_∂d - ∂f_∂a * ∂a_∂d
    C   .= ∂h_∂x
    mul!(C,  ∂h_∂a, ∂a_∂x, -1, 1) # C  = ∂h_∂x - ∂h_∂a * ∂a_∂x
    Dd  .= ∂h_∂d
    mul!(Dd, ∂h_∂a, ∂a_∂d, -1, 1) # Dd = ∂h_∂d - ∂h_∂a * ∂a_∂d
    fop .= ẋ
    # --- discretizing the linear continuous-time model ---
    sys = ss(A, B, C, D)
    sys_dis = c2d(sys, model.Ts, :zoh) # ZOH only (like ODE linearization)
    # --- extract discrete state-space matrices ---
    linmodel.A   .= @views sys_dis.A
    linmodel.Bu  .= @views sys_dis.B[:, 1:nu]
    linmodel.Bd  .= @views sys_dis.B[:, (nu + 1):(nu + nd)]
    linmodel.C   .= @views sys_dis.C
    linmodel.Dd  .= @views sys_dis.D[:, (nu + 1):(nu + nd)]
    # --- extract discrete fop and yop operating points ---
    linmodel.fop .= @views sys_dis.B[:, end] .+ x0 .+ model.xop
    linmodel.yop .= y
    return nothing
end

"Copy the matrices and vectors of `model` to `linmodel` if `model` is already linear."
function linearize_core!(linmodel::LinModel, model::LinModel, _ , _ , _ )
    linmodel.A   .= model.A
    linmodel.Bu  .= model.Bu
    linmodel.C   .= model.C
    linmodel.Bd  .= model.Bd
    linmodel.Dd  .= model.Dd
    linmodel.fop .= model.fop
    linmodel.yop .= model.yop
    return nothing
end