@testitem "SKF construction" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(sys,Ts,i_u=[1,2])
    kalmanfilter1 = SteadyKalmanFilter(linmodel)
    @test kalmanfilter1.nym == 2
    @test kalmanfilter1.nyu == 0
    @test kalmanfilter1.nxs == 2
    @test kalmanfilter1.nx̂ == 4
    @test kalmanfilter1.nint_ym == [1, 1]

    linmodel2 = LinModel(sys,Ts,i_d=[3])
    kalmanfilter2 = SteadyKalmanFilter(linmodel2, i_ym=[2])
    @test kalmanfilter2.nym == 1
    @test kalmanfilter2.nyu == 1
    @test kalmanfilter2.nxs == 1
    @test kalmanfilter2.nx̂ == 5
    @test kalmanfilter2.nint_ym == [1]

    kalmanfilter3 = SteadyKalmanFilter(linmodel, nint_ym=0)
    @test kalmanfilter3.nxs == 0
    @test kalmanfilter3.nx̂ == 2
    @test kalmanfilter3.nint_ym == [0, 0]

    kalmanfilter4 = SteadyKalmanFilter(linmodel, nint_ym=[2,2])
    @test kalmanfilter4.nxs == 4
    @test kalmanfilter4.nx̂ == 6

    skalmanfilter5 = SteadyKalmanFilter(linmodel2, σQ=[1,2,3,4], σQint_ym=[5, 6],  σR=[7, 8])
    @test skalmanfilter5.cov.Q̂ ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test skalmanfilter5.cov.R̂ ≈ Hermitian(diagm(Float64[49, 64]))

    linmodel3 = LinModel(append(tf(1,[1, 0]),tf(1,[10, 1]),tf(1,[-1, 1])), 0.1)
    skalmanfilter6 = SteadyKalmanFilter(linmodel3)
    @test skalmanfilter6.nxs == 2
    @test skalmanfilter6.nx̂ == 5
    @test skalmanfilter6.nint_ym == [0, 1, 1]

    kalmanfilter5 = SteadyKalmanFilter(linmodel, nint_u=[1,1])
    @test kalmanfilter5.nxs == 2
    @test kalmanfilter5.nx̂  == 4
    @test kalmanfilter5.nint_u  == [1, 1]
    @test kalmanfilter5.nint_ym == [0, 0]

    linmodel2 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    kalmanfilter6 = SteadyKalmanFilter(linmodel2)
    @test isa(kalmanfilter6, SteadyKalmanFilter{Float32})

    skalmanfilter9 = SteadyKalmanFilter(linmodel, 1:2, 0, [1, 1], I(4), I(2))
    @test skalmanfilter9.cov.Q̂ ≈ I(4)
    @test skalmanfilter9.cov.R̂ ≈ I(2)

    @test_throws DimensionMismatch SteadyKalmanFilter(linmodel, nint_ym=[1,1,1])
    @test_throws ArgumentError SteadyKalmanFilter(linmodel, nint_ym=[-1,0])
    @test_throws DimensionMismatch SteadyKalmanFilter(linmodel, nint_ym=0, σQ=[1])
    @test_throws DimensionMismatch SteadyKalmanFilter(linmodel, nint_ym=0, σR=[1,1,1])
    @test_throws ErrorException SteadyKalmanFilter(linmodel3, nint_ym=[1, 0, 0])
    model_unobs = LinModel([1 0;0 1.5], [1; 0], [1 0], zeros(2,0), zeros(1,0), 1.0)
    @test_throws ErrorException SteadyKalmanFilter(model_unobs, nint_ym=[1])
    @test_throws ErrorException KalmanFilter(model_unobs, nint_ym=[1], verify_obsv=true)
    @test isa(KalmanFilter(model_unobs, nint_ym=[1], verify_obsv=false), KalmanFilter)
    @test_throws ErrorException SteadyKalmanFilter(LinModel(tf(1,[10, 1]), 1.0), 1:1, 0, 0, [-1], [1])
    @test_throws ErrorException SteadyKalmanFilter(LinModel(tf(1, [1,0]), 1), nint_ym=[1])
    @test_throws ErrorException SteadyKalmanFilter(linmodel, nint_u=[1,1], nint_ym=[1,1])
end

@testitem "SKF estimator methods" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10,50], yop=[50,30])
    kalmanfilter1 = SteadyKalmanFilter(linmodel, nint_ym=[1, 1])
    u, y, d = [10, 50], [50, 30], Float64[]
    preparestate!(kalmanfilter1, y)
    @test updatestate!(kalmanfilter1, u, y) ≈ zeros(4)
    preparestate!(kalmanfilter1, y)
    @test updatestate!(kalmanfilter1, u, y, d) ≈ zeros(4)
    @test kalmanfilter1.x̂0 ≈ zeros(4)
    preparestate!(kalmanfilter1, y)
    @test evaloutput(kalmanfilter1) ≈ kalmanfilter1() ≈ [50, 30]
    @test evaloutput(kalmanfilter1, d) ≈ kalmanfilter1(d) ≈ [50, 30]
    @test initstate!(kalmanfilter1, [10, 50], [50, 30+1]) ≈ [zeros(3); [1]]
    @test kalmanfilter1.prepared[] == false
    linmodel2 = LinModel(append(tf(1, [1, 0]), tf(2, [10, 1])), 1.0)
    kalmanfilter2 = SteadyKalmanFilter(linmodel2, nint_u=[1, 1], direct=false)
    x = initstate!(kalmanfilter2, [10, 3], [0.5, 6+0.1])
    @test evaloutput(kalmanfilter2) ≈ [0.5, 6+0.1]
    @test updatestate!(kalmanfilter2, [10, 3], [0.5, 6+0.1]) ≈ x
    setstate!(kalmanfilter1, [1,2,3,4])
    @test kalmanfilter1.x̂0 ≈ [1,2,3,4]
    setstate!(kalmanfilter1, 8)
    @test kalmanfilter1.x̂0 ≈ [8,8,8,8]
    for i in 1:40
        preparestate!(kalmanfilter1, [50, 30])
        updatestate!(kalmanfilter1, [11, 52], [50, 30])
    end
    preparestate!(kalmanfilter1, [50, 30])
    @test kalmanfilter1() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(kalmanfilter1, [51, 32])
        updatestate!(kalmanfilter1, [10, 50], [51, 32])
    end
    preparestate!(kalmanfilter1, [51, 32])
    @test kalmanfilter1() ≈ [51, 32] atol=1e-3
    kalmanfilter2 = SteadyKalmanFilter(linmodel, nint_u=[1, 1], direct=false)
    for i in 1:40
        preparestate!(kalmanfilter2, [50, 30])
        updatestate!(kalmanfilter2, [11, 52], [50, 30])
    end
    @test kalmanfilter2() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(kalmanfilter2, [51, 32])
        updatestate!(kalmanfilter2, [10, 50], [51, 32])
    end
    @test kalmanfilter2() ≈ [51, 32] atol=1e-3
    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    kalmanfilter3 = SteadyKalmanFilter(linmodel3)
    preparestate!(kalmanfilter3, [0])
    x̂ = updatestate!(kalmanfilter3, [0], [0])
    @test x̂ ≈ [0, 0]
    @test isa(x̂, Vector{Float32})
    @test_throws ArgumentError updatestate!(kalmanfilter1, [10, 50])
    kalmanfilter4 = SteadyKalmanFilter(linmodel, nint_ym=[1, 1], direct=true)
    kalmanfilter4.x̂0 .= 7
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        preparestate!(kalmanfilter4, [55, NaN])
    )
    @test all(kalmanfilter4.x̂0 .≈ 7)
    kalmanfilter5 = SteadyKalmanFilter(linmodel, nint_ym=[1, 1], direct=false)
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        updatestate!(kalmanfilter5, [10, 50], [55, NaN])
    )
end 

@testitem "SKF set model" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(ss(0.5, 0.3, 1.0, 0, 10.0))
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    skalmanfilter = SteadyKalmanFilter(linmodel, nint_ym=0)
    @test_nowarn setmodel!(skalmanfilter, linmodel)
    @test_throws ErrorException setmodel!(skalmanfilter, deepcopy(linmodel))
    @test_throws ErrorException setmodel!(skalmanfilter, linmodel, Q̂=[0.01])
    @test_throws ErrorException setmodel!(skalmanfilter, linmodel, R̂=[0.01])
end

@testitem "SKF real-time simulations" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(tf(2, [10, 1]), 0.25)
    kalmanfilter1 = SteadyKalmanFilter(linmodel)
    times1 = zeros(5)
    for i=1:5
        times1[i] = savetime!(kalmanfilter1)
        preparestate!(kalmanfilter1, [1])
        updatestate!(kalmanfilter1, [1], [1])
        periodsleep(kalmanfilter1, true)
    end
    @test all(isapprox.(diff(times1[2:end]), 0.25, atol=0.05))
end
    
@testitem "KF construction" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10,50], yop=[50,30])
    kalmanfilter1 = KalmanFilter(linmodel)
    @test kalmanfilter1.nym == 2
    @test kalmanfilter1.nyu == 0
    @test kalmanfilter1.nxs == 2
    @test kalmanfilter1.nx̂ == 4
    @test kalmanfilter1.nint_ym == [1, 1]

    linmodel2 = LinModel(sys,Ts,i_d=[3])
    kalmanfilter2 = KalmanFilter(linmodel2, i_ym=[2])
    @test kalmanfilter2.nym == 1
    @test kalmanfilter2.nyu == 1
    @test kalmanfilter2.nxs == 1
    @test kalmanfilter2.nx̂ == 5

    kalmanfilter3 = KalmanFilter(linmodel, nint_ym=0)
    @test kalmanfilter3.nxs == 0
    @test kalmanfilter3.nx̂ == 2

    kalmanfilter4 = KalmanFilter(linmodel, nint_ym=[2,2])
    @test kalmanfilter4.nxs == 4
    @test kalmanfilter4.nx̂ == 6

    kalmanfilter5 = KalmanFilter(linmodel2, σQ=[1,2,3,4], σQint_ym=[5, 6],  σR=[7, 8])
    @test kalmanfilter5.cov.Q̂ ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test kalmanfilter5.cov.R̂ ≈ Hermitian(diagm(Float64[49, 64]))

    kalmanfilter6 = KalmanFilter(linmodel2, σP_0=[1,2,3,4], σPint_ym_0=[5,6])
    @test kalmanfilter6.cov.P̂_0 ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test kalmanfilter6.cov.P̂  ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test kalmanfilter6.cov.P̂_0 !== kalmanfilter6.cov.P̂

    kalmanfilter7 = KalmanFilter(linmodel, nint_u=[1,1])
    @test kalmanfilter7.nxs == 2
    @test kalmanfilter7.nx̂  == 4
    @test kalmanfilter7.nint_u  == [1, 1]
    @test kalmanfilter7.nint_ym == [0, 0]

    kalmanfilter8 = KalmanFilter(linmodel, 1:2, 0, [1, 1], I(4), I(4), I(2))
    @test kalmanfilter8.cov.P̂_0 ≈ I(4)
    @test kalmanfilter8.cov.Q̂ ≈ I(4)
    @test kalmanfilter8.cov.R̂ ≈ I(2)

    linmodel2 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    kalmanfilter8 = KalmanFilter(linmodel2)
    @test isa(kalmanfilter8, KalmanFilter{Float32})

    @test_throws DimensionMismatch KalmanFilter(linmodel, nint_ym=0, σP_0=[1])
end

@testitem "KF estimator methods" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10,50], yop=[50,30])
    kalmanfilter1 = KalmanFilter(linmodel)
    u, y, d = [10, 50], [50, 30], Float64[]
    preparestate!(kalmanfilter1, y)
    @test updatestate!(kalmanfilter1, u, y) ≈ zeros(4)
    preparestate!(kalmanfilter1, y)
    @test updatestate!(kalmanfilter1, u, y, d) ≈ zeros(4)
    @test kalmanfilter1.x̂0 ≈ zeros(4)
    preparestate!(kalmanfilter1, y)
    @test evaloutput(kalmanfilter1) ≈ kalmanfilter1() ≈ [50, 30]
    @test evaloutput(kalmanfilter1, d) ≈ kalmanfilter1(d) ≈ [50, 30]
    @test initstate!(kalmanfilter1, [10, 50], [50, 30+1]) ≈ [zeros(3); [1]]
    setstate!(kalmanfilter1, [1,2,3,4], diagm(.1:.1:.4))
    @test kalmanfilter1.x̂0 ≈ [1,2,3,4]
    @test kalmanfilter1.cov.P̂  ≈ diagm(.1:.1:.4)
    for i in 1:40
        preparestate!(kalmanfilter1, [50, 30])
        updatestate!(kalmanfilter1, [11, 52], [50, 30])
    end
    preparestate!(kalmanfilter1, [50, 30])
    @test kalmanfilter1() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(kalmanfilter1, [51, 32])
        updatestate!(kalmanfilter1, [10, 50], [51, 32])
    end
    preparestate!(kalmanfilter1, [51, 32])
    @test kalmanfilter1() ≈ [51, 32] atol=1e-3
    kalmanfilter2 = KalmanFilter(linmodel, nint_u=[1, 1], direct=false)
    for i in 1:40
        preparestate!(kalmanfilter2, [50, 30])
        updatestate!(kalmanfilter2, [11, 52], [50, 30])
    end
    @test kalmanfilter2() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(kalmanfilter2, [51, 32])
        updatestate!(kalmanfilter2, [10, 50], [51, 32])
    end
    @test kalmanfilter2() ≈ [51, 32] atol=1e-3
    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    kalmanfilter3 = KalmanFilter(linmodel3)
    preparestate!(kalmanfilter3, [0])
    x̂ = updatestate!(kalmanfilter3, [0], [0])
    @test x̂ ≈ [0, 0]
    @test isa(x̂, Vector{Float32})
    @test_throws ArgumentError updatestate!(kalmanfilter1, [10, 50])
    kalmanfilter4 = KalmanFilter(linmodel, direct=true)
    kalmanfilter4.x̂0 .= 7
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        preparestate!(kalmanfilter4, [55, NaN])
    )
    @test all(kalmanfilter4.x̂0 .≈ 7)
    kalmanfilter5 = KalmanFilter(linmodel, direct=false)
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        updatestate!(kalmanfilter5, [10,50], [55, NaN])
    )
end

@testitem "KF set model" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(ss(0.5, 0.3, 1.0, 0, 10.0))
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    kalmanfilter = KalmanFilter(linmodel, nint_ym=0)
    @test kalmanfilter.Â ≈ [0.5]
    preparestate!(kalmanfilter, [50.0])
    @test evaloutput(kalmanfilter) ≈ [50.0]
    preparestate!(kalmanfilter, [50.0])
    x̂ = updatestate!(kalmanfilter, [2.0], [50.0])
    @test x̂ ≈ [3.0]
    newlinmodel = LinModel(ss(0.2, 0.3, 1.0, 0, 10.0))
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[3.0], fop=[3.0])
    setmodel!(kalmanfilter, newlinmodel)
    @test kalmanfilter.Â ≈ [0.2]
    preparestate!(kalmanfilter, [55.0])
    @test evaloutput(kalmanfilter) ≈ [55.0]
    preparestate!(kalmanfilter, [55.0])
    x̂ = updatestate!(kalmanfilter, [3.0], [55.0])
    @test x̂ ≈ [3.0]
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[8.0], fop=[8.0])
    setmodel!(kalmanfilter, newlinmodel)
    @test kalmanfilter.x̂0 ≈ [3.0 - 8.0]
    setmodel!(kalmanfilter, Q̂=[1e-3], R̂=[1e-6])
    @test kalmanfilter.cov.Q̂ ≈ [1e-3]
    @test kalmanfilter.cov.R̂ ≈ [1e-6]
end

@testitem "Luenb. construction" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(sys,Ts,i_u=[1,2])
    lo1 = Luenberger(linmodel)
    @test lo1.nym == 2
    @test lo1.nyu == 0
    @test lo1.nxs == 2
    @test lo1.nx̂ == 4

    linmodel2 = LinModel(sys,Ts,i_d=[3])
    lo2 = Luenberger(linmodel2, i_ym=[2])
    @test lo2.nym == 1
    @test lo2.nyu == 1
    @test lo2.nxs == 1
    @test lo2.nx̂ == 5

    lo3 = Luenberger(linmodel, nint_ym=0)
    @test lo3.nxs == 0
    @test lo3.nx̂ == 2

    lo4 = Luenberger(linmodel, nint_ym=[2,2])
    @test lo4.nxs == 4
    @test lo4.nx̂ == 6

    lo5 = Luenberger(linmodel, nint_u=[1,1])
    @test lo5.nxs == 2
    @test lo5.nx̂  == 4
    @test lo5.nint_u  == [1, 1]
    @test lo5.nint_ym == [0, 0]

    linmodel2 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    lo6 = Luenberger(linmodel2)
    @test isa(lo6, Luenberger{Float32})

    @test_throws DimensionMismatch Luenberger(linmodel, nint_ym=[1,1,1])
    @test_throws ArgumentError Luenberger(linmodel, nint_ym=[-1,0])
    @test_throws ErrorException Luenberger(linmodel, poles=[0.5])
    @test_throws ErrorException Luenberger(linmodel, poles=fill(1.5, lo1.nx̂))
    @test_throws ErrorException Luenberger(LinModel(tf(1,[1, 0]),0.1), poles=[0.5,0.6])
end
    
@testitem "Luenb. estimator methods" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10,50], yop=[50,30])
    lo1 = Luenberger(linmodel, nint_ym=[1, 1])
    u, y, d = [10, 50], [50, 30], Float64[]
    preparestate!(lo1, y)
    @test updatestate!(lo1, u, y) ≈ zeros(4)
    preparestate!(lo1, y)
    @test updatestate!(lo1, u, y, d) ≈ zeros(4)
    @test lo1.x̂0 ≈ zeros(4)
    preparestate!(lo1, y)
    @test evaloutput(lo1) ≈ lo1() ≈ [50, 30]
    @test evaloutput(lo1, d) ≈ lo1(d) ≈ [50, 30]
    @test initstate!(lo1, [10, 50], [50, 30+1]) ≈ [zeros(3); [1]]
    setstate!(lo1, [1,2,3,4])
    @test lo1.x̂0 ≈ [1,2,3,4]
    for i in 1:40
        preparestate!(lo1, [50, 30])
        updatestate!(lo1, [11, 52], [50, 30])
    end
    preparestate!(lo1, [50, 30])
    @test lo1() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(lo1, [51, 32])
        updatestate!(lo1, [10, 50], [51, 32])
    end
    preparestate!(lo1, [51, 32])
    @test lo1() ≈ [51, 32] atol=1e-3
    lo2 = Luenberger(linmodel, nint_u=[1, 1], direct=false)
    for i in 1:40
        preparestate!(lo2, [50, 30])
        updatestate!(lo2, [11, 52], [50, 30])
    end
    @test lo2() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(lo2, [51, 32])
        updatestate!(lo2, [10, 50], [51, 32])
    end
    @test lo2() ≈ [51, 32] atol=1e-3
    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    lo3 = Luenberger(linmodel3)
    preparestate!(lo3, [0])
    x̂ = updatestate!(lo3, [0], [0])
    @test x̂ ≈ [0, 0]
    @test isa(x̂, Vector{Float32})
    @test_throws ErrorException setstate!(lo1, [1,2,3,4], diagm(.1:.1:.4))
    lo4 = Luenberger(linmodel, nint_ym=[1, 1], direct=true)
    lo4.x̂0 .= 7
    @test_logs(
        (:warn, "NaN values in the Luenberger measurements ym: skipping correction step"),
        preparestate!(lo4, [55, NaN])
    )
    @test all(lo4.x̂0 .≈ 7)
    lo5 = Luenberger(linmodel, nint_ym=[1, 1], direct=false)
    @test_logs(
        (:warn, "NaN values in the Luenberger measurements ym: skipping correction step"),
        updatestate!(lo5, [10, 50], [55, NaN])
    )
end

@testitem "Luenb. set model" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(ss(0.5, 0.3, 1.0, 0, 10.0))
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    lo = Luenberger(linmodel, nint_ym=0)
    @test_nowarn setmodel!(lo, linmodel)
    @test_throws ErrorException setmodel!(lo, deepcopy(linmodel))
end

@testitem "IM construction" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(sys,Ts,i_u=[1,2])
    internalmodel1 = InternalModel(linmodel)
    @test internalmodel1.nym == 2
    @test internalmodel1.nyu == 0
    @test internalmodel1.nxs == 2
    @test internalmodel1.nx̂ == 2

    linmodel2 = LinModel(sys,Ts,i_d=[3])
    internalmodel2 = InternalModel(linmodel2,i_ym=[2])
    @test internalmodel2.nym == 1
    @test internalmodel2.nyu == 1
    @test internalmodel2.nxs == 1
    @test internalmodel2.nx̂ == 4

    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 2, solver=nothing, p=linmodel2)
    internalmodel3 = InternalModel(nonlinmodel)
    @test internalmodel3.nym == 2
    @test internalmodel3.nyu == 0
    @test internalmodel3.nxs == 2
    @test internalmodel3.nx̂  == 4

    stoch_ym_tf = tf([1, -0.3],[1, -0.5],Ts)*tf([1,0],[1,-1],Ts).*I(2)
    internalmodel4 = InternalModel(linmodel2,stoch_ym=stoch_ym_tf)
    @test internalmodel4.nym == 2
    @test internalmodel4.nyu == 0
    @test internalmodel4.nxs == 4
    @test internalmodel4.nx̂ == 4

    stoch_ym_ss=minreal(ss(stoch_ym_tf))
    internalmodel5 = InternalModel(linmodel2,stoch_ym=stoch_ym_ss)
    @test internalmodel5.nym == 2
    @test internalmodel5.nyu == 0
    @test internalmodel5.nxs == 4
    @test internalmodel5.nx̂ == 4
    @test internalmodel5.As ≈ stoch_ym_ss.A
    @test internalmodel5.Bs ≈ stoch_ym_ss.B
    @test internalmodel5.Cs ≈ stoch_ym_ss.C
    @test internalmodel5.Ds ≈ stoch_ym_ss.D

    stoch_ym_resample = c2d(d2c(ss(1,1,1,1,linmodel2.Ts), :tustin), 2linmodel2.Ts, :tustin)
    internalmodel6 = InternalModel(linmodel2, i_ym=[2], stoch_ym=stoch_ym_resample)
    @test internalmodel6.As ≈ internalmodel2.As
    @test internalmodel6.Bs ≈ internalmodel2.Bs
    @test internalmodel6.Cs ≈ internalmodel2.Cs
    @test internalmodel6.Ds ≈ internalmodel2.Ds

    stoch_ym_cont = ss(zeros(2,2), I(2), I(2), zeros(2,2))
    stoch_ym_disc = c2d(stoch_ym_cont, linmodel2.Ts, :tustin)
    internalmodel7 = InternalModel(linmodel2, stoch_ym=stoch_ym_cont)
    @test internalmodel7.As ≈ stoch_ym_disc.A
    @test internalmodel7.Bs ≈ stoch_ym_disc.B
    @test internalmodel7.Cs ≈ stoch_ym_disc.C
    @test internalmodel7.Ds ≈ stoch_ym_disc.D

    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    internalmodel8 = InternalModel(linmodel3)
    @test isa(internalmodel8, InternalModel{Float32})

    function fq_dae!(ẋ, res, x, a, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        res[] = x[] - a[]
        return nothing
    end
    function h_dae!(y, x, a, d, _ )
        y[] = 2 * x[] + a[] + 0.1 * d[]
    end
    dae = NonLinModelDAE(fq_dae!, h_dae!, 1000.0, 1, 1, 1, 1, 1; p=[0.001])
    internalmodel9 = InternalModel(dae)  

    unstablemodel = LinModel(ss(diagm([0.5, -0.5, 1.5]), ones(3,1), I, 0, 1))
    @test_throws ErrorException InternalModel(unstablemodel)
    @test_throws ErrorException InternalModel(linmodel, i_ym=[1,4])
    @test_throws ErrorException InternalModel(linmodel, i_ym=[2,2])
    @test_throws ErrorException InternalModel(linmodel, stoch_ym=ss(1,1,1,1,Ts))
    @test_throws ErrorException InternalModel(linmodel, stoch_ym=ss(1,1,1,0,Ts).*I(2))
end    
    
@testitem "IM estimator methods" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]) , uop=[10,50], yop=[50,30])
    internalmodel1 = InternalModel(linmodel)
    u, y, d = [10, 50], [50, 30] .+ 1, Float64[]
    preparestate!(internalmodel1, y)
    @test updatestate!(internalmodel1, u, y) ≈ zeros(2)
    preparestate!(internalmodel1, y)
    @test updatestate!(internalmodel1, u, y, d) ≈ zeros(2)
    @test internalmodel1.x̂d ≈ internalmodel1.x̂0 ≈ zeros(2)
    @test internalmodel1.x̂s ≈ ones(2)
    preparestate!(internalmodel1, y)
    @test evaloutput(internalmodel1, d) ≈ [51,31]
    @test initstate!(internalmodel1, [10, 50], [50, 30]) ≈ zeros(2)
    @test internalmodel1.x̂s ≈ zeros(2)
    setstate!(internalmodel1, [1,2])
    @test internalmodel1.x̂0 ≈ [1,2]
    setstate!(internalmodel1, 8)
    @test internalmodel1.x̂0 ≈ [8,8]
    linmodel2 = LinModel(append(tf(3, [5, 1]), tf(2, [10, 1])), 1.0)
    stoch_ym = append(tf([2.5, 1],[1.2, 1, 0]),tf([1.5, 1], [1.3, 1, 0]))
    internalmodel2 = InternalModel(linmodel2; stoch_ym)
    initstate!(internalmodel2, [1, 2], [3+0.1, 4+0.5])
    @test internalmodel2.x̂d ≈ internalmodel2.Â*internalmodel2.x̂d + internalmodel2.B̂u*[1, 2]
    preparestate!(internalmodel2, [3+0.1, 4+0.5])
    ŷ = evaloutput(internalmodel2)
    @test ŷ ≈ [3+0.1, 4+0.5]
    x̂s = internalmodel2.x̂s
    @test x̂s ≈ internalmodel2.Âs*x̂s + internalmodel2.B̂s*internalmodel2.ŷs
    updatestate!(internalmodel2, [1, 2], [-13, -14])
    preparestate!(internalmodel2, [13, 14])
    ŷ = internalmodel2()
    @test ŷ ≈ [13, 14]
    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    internalmodel3 = InternalModel(linmodel3)
    preparestate!(internalmodel3, [0])
    x̂ = updatestate!(internalmodel3, [0], [0])
    @test x̂ ≈ [0]
    @test isa(x̂, Vector{Float32})
    @test_throws ErrorException setstate!(internalmodel1, [1,2,3,4], diagm(.1:.1:.4))
    internalmodel4 = InternalModel(linmodel)
    internalmodel4.ŷs .= 7
    @test_logs(
        (:warn, "NaN values in the internal model measurements ym: assigning them ŷs=0"),
        preparestate!(internalmodel4, [50+7, NaN])
    )
    @test internalmodel4.ŷs ≈ [7, 0]
    function fq_dae!(ẋ, res, x, a, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        res[] = x[] - a[]
        return nothing
    end
    function h_dae!(y, x, a, d, _ )
        y[] = 2 * x[] + a[] + 0.1 * d[]
    end
    dae = NonLinModelDAE(fq_dae!, h_dae!, 1000.0, 1, 1, 1, 1, 1; p=[0.001])
    internalmodel5 = InternalModel(dae)
    initstate!(internalmodel5, [0], [0], [0])
    preparestate!(internalmodel5, [6], [0])
    updatestate!(internalmodel5, [0], [6], [0])
    @test internalmodel5.x̂d ≈ [0]
    @test internalmodel5.x̂s ≈ [6]
    buffer = internalmodel5.buffer
    x̂0next, k̄, ûi, di = buffer.x̂, buffer.k̄, buffer.ûi, buffer.di
    û0, û0next = buffer.û, buffer.ûnext
    @test_nowarn ModelPredictiveControl.f̂!( 
        x̂0next, û0, û0next, k̄, ûi, di, internalmodel5, dae, [0], [0], [0], [0], [0]
    ) # for coverage

    internalmodel6 = InternalModel(linmodel, i_ym=[1])
    preparestate!(internalmodel6, [57])
    updatestate!(internalmodel6, [10, 50], [57])
    @test internalmodel6.x̂d ≈ [0, 0]
    @test internalmodel6.x̂s ≈ [7]
    buffer = internalmodel6.buffer
    x̂0next, k̄, ûi, di = buffer.x̂, buffer.k̄, buffer.ûi, buffer.di
    û0, û0next = buffer.û, buffer.ûnext
    @test_nowarn ModelPredictiveControl.f̂!( 
        x̂0next, û0, û0next, k̄, ûi, di, 
        internalmodel6, linmodel, [0, 0], [10, 50], Float64[], [10, 50], Float64[]
    ) # for coverage
    
end

@testitem "IM set model" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(ss(0.5, 0.3, 1.0, 0, 10.0))
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    internalmodel = InternalModel(linmodel)
    @test internalmodel.Â ≈ [0.5]
    preparestate!(internalmodel, [50.0])
    @test evaloutput(internalmodel) ≈ [50.0]
    preparestate!(internalmodel, [50.0])
    x̂ = updatestate!(internalmodel, [2.0], [50.0])
    @test x̂ ≈ [3.0]
    newlinmodel = LinModel(ss(0.2, 0.3, 1.0, 0, 10.0))
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[3.0], fop=[3.0])
    setmodel!(internalmodel, newlinmodel)
    @test internalmodel.Â ≈ [0.2]
    preparestate!(internalmodel, [55.0])
    @test evaloutput(internalmodel) ≈ [55.0]
    preparestate!(internalmodel, [55.0])
    x̂ = updatestate!(internalmodel, [3.0], [55.0])
    @test x̂ ≈ [3.0]
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[8.0], fop=[8.0])
    setmodel!(internalmodel, newlinmodel)
    @test internalmodel.x̂0 ≈ [3.0 - 8.0]
end
 
@testitem "UKF construction" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(sys,Ts,i_d=[3])
    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Du*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, solver=nothing, p=linmodel)

    ukf1 = UnscentedKalmanFilter(linmodel)
    @test ukf1.nym == 2
    @test ukf1.nyu == 0
    @test ukf1.nxs == 2
    @test ukf1.nx̂ == 6

    ukf2 = UnscentedKalmanFilter(nonlinmodel)
    @test ukf2.nym == 2
    @test ukf2.nyu == 0
    @test ukf2.nxs == 2
    @test ukf2.nx̂ == 6

    ukf3 = UnscentedKalmanFilter(nonlinmodel, i_ym=[2])
    @test ukf3.nym == 1
    @test ukf3.nyu == 1
    @test ukf3.nxs == 1
    @test ukf3.nx̂ == 5

    ukf4 = UnscentedKalmanFilter(nonlinmodel, σQ=[1,2,3,4], σQint_ym=[5, 6],  σR=[7, 8])
    @test ukf4.cov.Q̂ ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test ukf4.cov.R̂ ≈ Hermitian(diagm(Float64[49, 64]))
    
    ukf5 = UnscentedKalmanFilter(nonlinmodel, nint_ym=[2,2])
    @test ukf5.nxs == 4
    @test ukf5.nx̂ == 8

    ukf6 = UnscentedKalmanFilter(nonlinmodel, σP_0=[1,2,3,4], σPint_ym_0=[5,6])
    @test ukf6.cov.P̂_0 ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test ukf6.cov.P̂  ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test ukf6.cov.P̂_0 !== ukf6.cov.P̂

    ukf7 = UnscentedKalmanFilter(nonlinmodel, α=0.1, β=4, κ=0.2)
    @test ukf7.γ ≈ 0.1*√(ukf7.nx̂+0.2)
    @test ukf7.Ŝ[1, 1] ≈ 2 - 0.1^2 + 4 - ukf7.nx̂/(ukf7.γ^2)

    ukf8 = UnscentedKalmanFilter(nonlinmodel, nint_u=[1, 1], nint_ym=[0, 0])
    @test ukf8.nxs == 2
    @test ukf8.nx̂  == 6
    @test ukf8.nint_u  == [1, 1]
    @test ukf8.nint_ym == [0, 0]

    ukf9 = UnscentedKalmanFilter(nonlinmodel, 1:2, 0, [1, 1], I(6), I(6), I(2), 0.1, 2, 0)
    @test ukf9.cov.P̂_0 ≈ I(6)
    @test ukf9.cov.Q̂ ≈ I(6)
    @test ukf9.cov.R̂ ≈ I(2)

    linmodel2 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    ukf10 = UnscentedKalmanFilter(linmodel2)
    @test isa(ukf10, UnscentedKalmanFilter{Float32})
end

@testitem "UKF estimator methods" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10, 50], yop=[50, 30])
    function f!(xnext, x,u,_,model)
        mul!(xnext, model.A, x)
        mul!(xnext, model.Bu, u, 1, 1)
        return nothing
    end
    function h!(y, x,_,model)
        mul!(y, model.C, x)
        return nothing
    end
    nonlinmodel = NonLinModel(f!, h!, Ts, 2, 2, 2, solver=nothing, p=linmodel)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30])
    ukf1 = UnscentedKalmanFilter(nonlinmodel)
    u, y, d = [10, 50], [50, 30], Float64[]
    preparestate!(ukf1, y)
    @test updatestate!(ukf1, u, y) ≈ zeros(4) atol=1e-9
    preparestate!(ukf1, y)
    @test updatestate!(ukf1, u, y, d) ≈ zeros(4) atol=1e-9
    @test ukf1.x̂0 ≈ zeros(4) atol=1e-9
    preparestate!(ukf1, y)
    @test evaloutput(ukf1) ≈ ukf1() ≈ [50, 30]
    @test evaloutput(ukf1, d) ≈ ukf1(d) ≈ [50, 30]
    @test initstate!(ukf1, [10, 50], [50, 30+1]) ≈ zeros(4) atol=1e-9
    setstate!(ukf1, [1,2,3,4], diagm(.1:.1:.4))
    @test ukf1.x̂0 ≈ [1,2,3,4]
    @test ukf1.cov.P̂ ≈ diagm(.1:.1:.4)
    for i in 1:40
        preparestate!(ukf1, [50, 30])
        updatestate!(ukf1, [11, 52], [50, 30])
    end
    preparestate!(ukf1, [50, 30])
    @test ukf1() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(ukf1, [51, 32])
        updatestate!(ukf1, [10, 50], [51, 32])
    end
    preparestate!(ukf1, [51, 32])
    @test ukf1() ≈ [51, 32] atol=1e-3
    ukf2 = UnscentedKalmanFilter(linmodel, nint_u=[1, 1], nint_ym=[0, 0], direct=false)
    for i in 1:40
        preparestate!(ukf2, [50, 30])
        updatestate!(ukf2, [11, 52], [50, 30])
    end
    @test ukf2() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(ukf2, [51, 32])
        updatestate!(ukf2, [10, 50], [51, 32])
    end
    @test ukf2() ≈ [51, 32] atol=1e-3
    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    ukf3 = UnscentedKalmanFilter(linmodel3)
    preparestate!(ukf3, [0])
    x̂ = updatestate!(ukf3, [0], [0])
    @test x̂ ≈ [0, 0] atol=1e-3
    @test isa(x̂, Vector{Float32})
    ukf4 = UnscentedKalmanFilter(linmodel, direct=true)
    ukf4.x̂0 .= 7
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        preparestate!(ukf4, [55, NaN])
    )
    @test all(ukf4.x̂0 .≈ 7)
    ukf5 = UnscentedKalmanFilter(linmodel, direct=false)
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        updatestate!(ukf5, [10, 50], [55, NaN])
    )
end

@testitem "UKF set model" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(ss(0.5, 0.3, 1.0, 0, 10.0))
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    ukf1 = UnscentedKalmanFilter(linmodel, nint_ym=0)
    @test ukf1.Â ≈ [0.5]
    preparestate!(ukf1, [50.0])
    @test evaloutput(ukf1) ≈ [50.0]
    preparestate!(ukf1, [50.0])
    x̂ = updatestate!(ukf1, [2.0], [50.0])
    @test x̂ ≈ [3.0]
    newlinmodel = LinModel(ss(0.2, 0.3, 1.0, 0, 10.0))
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[3.0], fop=[3.0])
    setmodel!(ukf1, newlinmodel)
    @test ukf1.Â ≈ [0.2]
    preparestate!(ukf1, [55.0])
    @test evaloutput(ukf1) ≈ [55.0]
    preparestate!(ukf1, [55.0])
    x̂ = updatestate!(ukf1, [3.0], [55.0])
    @test x̂ ≈ [3.0]
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[8.0], fop=[8.0])
    setmodel!(ukf1, newlinmodel)
    @test ukf1.x̂0 ≈ [3.0 - 8.0]
    setmodel!(ukf1, Q̂=[1e-3], R̂=[1e-6])
    @test ukf1.cov.Q̂ ≈ [1e-3]
    @test ukf1.cov.R̂ ≈ [1e-6]
    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Du*d
    nonlinmodel = NonLinModel(f, h, 10.0, 1, 1, 1, solver=nothing, p=linmodel)
    ukf2 = UnscentedKalmanFilter(nonlinmodel, nint_ym=0)
    setmodel!(ukf2, Q̂=[1e-3], R̂=[1e-6])
    @test ukf2.cov.Q̂ ≈ [1e-3]
    @test ukf2.cov.R̂ ≈ [1e-6]
    @test_throws ErrorException setmodel!(ukf2, deepcopy(nonlinmodel))
end

@testitem "EKF construction" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    using DifferentiationInterface
    import FiniteDiff
    linmodel = LinModel(sys,Ts,i_d=[3])
    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Du*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, solver=nothing, p=linmodel)

    ekf1 = ExtendedKalmanFilter(linmodel)
    @test ekf1.nym == 2
    @test ekf1.nyu == 0
    @test ekf1.nxs == 2
    @test ekf1.nx̂ == 6

    ekf2 = ExtendedKalmanFilter(nonlinmodel)
    @test ekf2.nym == 2
    @test ekf2.nyu == 0
    @test ekf2.nxs == 2
    @test ekf2.nx̂ == 6

    ekf3 = ExtendedKalmanFilter(nonlinmodel, i_ym=[2])
    @test ekf3.nym == 1
    @test ekf3.nyu == 1
    @test ekf3.nxs == 1
    @test ekf3.nx̂ == 5

    ekf4 = ExtendedKalmanFilter(nonlinmodel, σQ=[1,2,3,4], σQint_ym=[5, 6],  σR=[7, 8])
    @test ekf4.cov.Q̂ ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test ekf4.cov.R̂ ≈ Hermitian(diagm(Float64[49, 64]))
    
    ekf5 = ExtendedKalmanFilter(nonlinmodel, nint_ym=[2,2])
    @test ekf5.nxs == 4
    @test ekf5.nx̂ == 8

    ekf6 = ExtendedKalmanFilter(nonlinmodel, σP_0=[1,2,3,4], σPint_ym_0=[5,6])
    @test ekf6.cov.P̂_0 ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test ekf6.cov.P̂  ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test ekf6.cov.P̂_0 !== ekf6.cov.P̂

    ekf7 = ExtendedKalmanFilter(nonlinmodel, nint_u=[1,1], nint_ym=[0,0])
    @test ekf7.nxs == 2
    @test ekf7.nx̂  == 6
    @test ekf7.nint_u  == [1, 1]
    @test ekf7.nint_ym == [0, 0]

    ekf8 = ExtendedKalmanFilter(nonlinmodel, 1:2, 0, [1, 1], I(6), I(6), I(2))
    @test ekf8.cov.P̂_0 ≈ I(6)
    @test ekf8.cov.Q̂ ≈ I(6)
    @test ekf8.cov.R̂ ≈ I(2)

    ekf9 = ExtendedKalmanFilter(nonlinmodel, jacobian=AutoFiniteDiff())
    @test ekf9.jacobian === AutoFiniteDiff()

    linmodel2 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    ekf8 = ExtendedKalmanFilter(linmodel2)
    @test isa(ekf8, ExtendedKalmanFilter{Float32})
end

@testitem "EKF estimator methods" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    using DifferentiationInterface
    import FiniteDiff
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10, 50], yop=[50,30])
    function f!(xnext, x,u,_,model)
        mul!(xnext, model.A, x)
        mul!(xnext, model.Bu, u, 1, 1)
        return nothing
    end
    function h!(y, x,_,model)
        mul!(y, model.C, x)
        return nothing
    end
    nonlinmodel = NonLinModel(f!, h!, Ts, 2, 2, 2, solver=nothing, p=linmodel)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30])
    ekf1 = ExtendedKalmanFilter(nonlinmodel)
    u, y, d = [10, 50], [50, 30], Float64[]
    preparestate!(ekf1, y)
    @test updatestate!(ekf1, u, y) ≈ zeros(4) atol=1e-9
    preparestate!(ekf1, y)
    @test updatestate!(ekf1, u, y, d) ≈ zeros(4) atol=1e-9
    @test ekf1.x̂0 ≈ zeros(4) atol=1e-9
    preparestate!(ekf1, y)
    @test evaloutput(ekf1) ≈ ekf1() ≈ [50, 30]
    @test evaloutput(ekf1, d) ≈ ekf1(d) ≈ [50, 30]
    @test initstate!(ekf1, [10, 50], [50, 30+1]) ≈ zeros(4);
    setstate!(ekf1, [1,2,3,4], diagm(.1:.1:.4))
    @test ekf1.x̂0 ≈ [1,2,3,4]
    @test ekf1.cov.P̂ ≈ diagm(.1:.1:.4)
    for i in 1:40
        preparestate!(ekf1, [50, 30])
        updatestate!(ekf1, [11, 52], [50, 30])
    end
    preparestate!(ekf1, [50, 30])
    @test ekf1() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(ekf1, [51, 32])
        updatestate!(ekf1, [10, 50], [51, 32])
    end
    preparestate!(ekf1, [51, 32])
    @test ekf1() ≈ [51, 32] atol=1e-3
    ekf2 = ExtendedKalmanFilter(linmodel, nint_u=[1, 1], nint_ym=[0, 0], direct=false)
    for i in 1:40
        preparestate!(ekf2, [50, 30])
        updatestate!(ekf2, [11, 52], [50, 30])
    end
    @test ekf2() ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(ekf2, [51, 32])
        updatestate!(ekf2, [10, 50], [51, 32])
    end
    @test ekf2() ≈ [51, 32] atol=1e-3
    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    ekf3 = ExtendedKalmanFilter(linmodel3)
    preparestate!(ekf3, [0])
    x̂ = updatestate!(ekf3, [0], [0])
    @test x̂ ≈ [0, 0]
    @test isa(x̂, Vector{Float32})
    ekf4 = ExtendedKalmanFilter(nonlinmodel, jacobian=AutoFiniteDiff())
    preparestate!(ekf4, [50, 30])
    @test updatestate!(ekf4, [10, 50], [50, 30]) ≈ zeros(4) atol=1e-9
    preparestate!(ekf4, [50, 30])
    @test evaloutput(ekf4) ≈ ekf4() ≈ [50, 30]
    ekf5 = ExtendedKalmanFilter(linmodel, direct=true)
    ekf5.x̂0 .= 7
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        preparestate!(ekf5, [55, NaN])
    )
    @test all(ekf5.x̂0 .≈ 7)
    ekf6 = ExtendedKalmanFilter(linmodel, direct=false)
    @test_logs(
        (:warn, "NaN values in the Kalman filter measurements ym: skipping correction step"),
        updatestate!(ekf6, [10, 50], [55, NaN])
    )
end

@testitem "EKF set model" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(ss(0.5, 0.3, 1.0, 0, 10.0))
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    ekf1 = ExtendedKalmanFilter(linmodel, nint_ym=0)
    @test ekf1.Â ≈ [0.5]
    preparestate!(ekf1, [50.0])
    @test evaloutput(ekf1) ≈ [50.0]
    preparestate!(ekf1, [50.0])
    x̂ = updatestate!(ekf1, [2.0], [50.0])
    @test x̂ ≈ [3.0]
    newlinmodel = LinModel(ss(0.2, 0.3, 1.0, 0, 10.0))
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[3.0], fop=[3.0])
    setmodel!(ekf1, newlinmodel)
    @test ekf1.Â ≈ [0.2]
    preparestate!(ekf1, [55.0])
    @test evaloutput(ekf1) ≈ [55.0]
    preparestate!(ekf1, [55.0])
    x̂ = updatestate!(ekf1, [3.0], [55.0])
    @test x̂ ≈ [3.0]
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[8.0], fop=[8.0])
    setmodel!(ekf1, newlinmodel)
    @test ekf1.x̂0 ≈ [3.0 - 8.0]
    setmodel!(ekf1, Q̂=[1e-3], R̂=[1e-6])
    @test ekf1.cov.Q̂ ≈ [1e-3]
    @test ekf1.cov.R̂ ≈ [1e-6]
    f(x,u,d,_) = linmodel.A*x + linmodel.Bu*u + linmodel.Bd*d
    h(x,d,_)   = linmodel.C*x + linmodel.Du*d
    nonlinmodel = NonLinModel(f, h, 10.0, 1, 1, 1)
    ekf2 = ExtendedKalmanFilter(nonlinmodel, nint_ym=0)
    setmodel!(ekf2, Q̂=[1e-3], R̂=[1e-6])
    @test ekf2.cov.Q̂ ≈ [1e-3]
    @test ekf2.cov.R̂ ≈ [1e-6]
    @test_throws ErrorException setmodel!(ekf2, deepcopy(nonlinmodel))
end

@testitem "MHE construction (LinModel)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, SparseArrays
    import FiniteDiff
    linmodel = LinModel(sys,Ts,i_d=[3])

    mhe1 = MovingHorizonEstimator(linmodel, He=5)
    @test mhe1.nym == 2
    @test mhe1.nyu == 0
    @test mhe1.nxs == 2
    @test mhe1.nx̂ == 6
    @test size(mhe1.Ẽ, 2) == 6*mhe1.nx̂
    @test all(isfinite, mhe1.U0[1:2])
    @test all(isnan,    mhe1.Y0m[1:2])
    @test all(isfinite, mhe1.Yem[1:2])
    @test all(isfinite, mhe1.D0[1:1])
    @test all(isfinite, mhe1.De[1:1])

    mhe3 = MovingHorizonEstimator(linmodel, He=5, i_ym=[2])
    @test mhe3.nym == 1
    @test mhe3.nyu == 1
    @test mhe3.nxs == 1
    @test mhe3.nx̂ == 5

    mhe4 = MovingHorizonEstimator(linmodel, He=5, σQ=[1,2,3,4], σQint_ym=[5, 6], σR=[7, 8])
    @test mhe4.cov.Q̂ ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test mhe4.cov.R̂ ≈ Hermitian(diagm(Float64[49, 64]))
    
    mhe5 = MovingHorizonEstimator(linmodel, He=5, nint_ym=[2,2])
    @test mhe5.nxs == 4
    @test mhe5.nx̂ == 8

    mhe6 = MovingHorizonEstimator(linmodel, He=5, σP_0=[1,2,3,4], σPint_ym_0=[5,6])
    @test mhe6.cov.P̂_0       ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test mhe6.P̂arr_old ≈ Hermitian(diagm(Float64[1, 4, 9 ,16, 25, 36]))
    @test mhe6.cov.P̂_0 !== mhe6.P̂arr_old

    mhe7 = MovingHorizonEstimator(linmodel, He=10)
    @test mhe7.He == 10
    @test length(mhe7.X̂0_old)  == mhe7.He*6
    @test length(mhe7.Y0m) == mhe7.He*2
    @test length(mhe7.U0)  == mhe7.He*2
    @test length(mhe7.D0)  == (mhe7.He+mhe7.direct)*1

    mhe8 = MovingHorizonEstimator(linmodel, He=5, nint_u=[1, 1], nint_ym=[0, 0])
    @test mhe8.nxs == 2
    @test mhe8.nx̂  == 6
    @test mhe8.nint_u  == [1, 1]
    @test mhe8.nint_ym == [0, 0]

    mhe9 = MovingHorizonEstimator(linmodel, He=5, transcription=SingleShooting())
    @test mhe9.transcription isa SingleShooting
    @test length(mhe9.Z̃) == mhe9.nx̂ + mhe9.nx̂*mhe9.He

    mhe10 = MovingHorizonEstimator(linmodel, He=5, transcription=MultipleShooting())
    @test mhe10.transcription isa MultipleShooting
    @test length(mhe10.Z̃) == mhe10.nx̂ + mhe10.nx̂*mhe10.He + mhe10.nx̂*mhe10.He 

    mhe12 = MovingHorizonEstimator(linmodel, He=5, Cwt=1e3)
    @test size(mhe12.Ẽ, 2) == 6*mhe12.nx̂ + 1
    @test mhe12.C == 1e3

    linmodel2 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    mhe13 = MovingHorizonEstimator(linmodel2, He=5)
    @test isa(mhe13, MovingHorizonEstimator{Float32})   
    
    covestim = SteadyKalmanFilter(linmodel)
    σP_0 = 1:4
    σPint_ym_0 = 5:6
    mhe14 = MovingHorizonEstimator(linmodel; He=1, σP_0, σPint_ym_0, covestim)
    @test mhe14.cov.invP̄ ≈ inv(diagm((1:6).^2))
    preparestate!(mhe14, linmodel.yop, linmodel.dop)
    @test mhe14.cov.invP̄ ≈ inv(diagm((1:6).^2))

    covestim = SteadyKalmanFilter(linmodel)
    σP_0 = nothing
    mhe15 = MovingHorizonEstimator(linmodel; He=1, σP_0, covestim)
    @test mhe15.cov.invP̄ ≈ inv(covestim.cov.P̂)

    function gcl(X̂e, _ , _ , _ , _ , _ , _ , _ , _ , nc, ε)
        gc = X̂e .- 100 .- ε   
        return [gc; zeros(nc .- length(X̂e))]
    end
    He = 3
    nx̂ = linmodel.nx
    nc = nx̂*(He+1)
    mhe16 = MovingHorizonEstimator(linmodel, nint_ym=0, Cwt=1e5, He=He, gc=gcl, nc=nc, p=nc)
    @test mhe16.con.nc == nc
    @test mhe16.nε > 0
    @test mhe16.He == 3

    He, i_ym, nint_u, nint_ym = 1, 1:2, 0, 0
    P̂_0 = fill(0.5, 4, 4)
    P̂_0[diagind(P̂_0)] .= 1.0
    Q̂ = 0.5*P̂_0
    R̂ = sparse([0.25 0; 0 0.25]) # to improve coverage of `inv!` 
    mhe17 = MovingHorizonEstimator(linmodel, He, i_ym, nint_u, nint_ym, P̂_0, Q̂, R̂)
    @test mhe17.cov.invP̄    ≈ inv(P̂_0)
    @test mhe17.cov.invQ̂_He ≈ inv(Q̂)
    @test mhe17.cov.invR̂_He ≈ inv(Matrix(R̂))
    
    @test_throws ArgumentError MovingHorizonEstimator(linmodel)
    @test_throws ArgumentError MovingHorizonEstimator(linmodel, He=0)
    @test_throws ArgumentError MovingHorizonEstimator(linmodel, Cwt=-1)
    @test_throws ArgumentError MovingHorizonEstimator(linmodel, He=1, σP_0=nothing)
    @test_throws PosDefException MovingHorizonEstimator(
        linmodel, He, i_ym, nint_u, nint_ym, zeros(4, 4), Q̂, R̂
    )
    @test_throws PosDefException MovingHorizonEstimator(
        linmodel, He, i_ym, nint_u, nint_ym, P̂_0, zeros(4, 4), R̂
    )
    @test_throws PosDefException MovingHorizonEstimator(
        linmodel, He, i_ym, nint_u, nint_ym, P̂_0, Q̂, zeros(2, 2)
    )

end

@testitem "MHE construction (NonLinModel)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    using JuMP, Ipopt, DifferentiationInterface
    import FiniteDiff
    linmodel = LinModel(sys,Ts,i_d=[3])
    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, solver=nothing, p=linmodel)

    mhe2 = MovingHorizonEstimator(nonlinmodel, He=5, hessian=false)
    @test mhe2.nym == 2
    @test mhe2.nyu == 0
    @test mhe2.nxs == 2
    @test mhe2.nx̂ == 6
    @test size(mhe2.Ẽ, 2) == 6*mhe2.nx̂

    mhe3 = MovingHorizonEstimator(nonlinmodel, He=5, transcription=MultipleShooting(), hessian=false)
    @test mhe3.transcription isa MultipleShooting
    
    mhe4 = MovingHorizonEstimator(nonlinmodel, He=5, transcription=SingleShooting(), hessian=false)
    @test mhe4.transcription isa SingleShooting

    I_6 = Matrix{Float64}(I, 6, 6)
    I_2 = Matrix{Float64}(I, 2, 2)
    optim = Model(Ipopt.Optimizer)
    mhe9 = MovingHorizonEstimator(nonlinmodel, 5, 1:2, 0, [1, 1], I_6, I_6, I_2, 1e5; optim, hessian=false)
    @test mhe9.cov.P̂_0 ≈ I(6)
    @test mhe9.cov.Q̂ ≈ I(6)
    @test mhe9.cov.R̂ ≈ I(2)

    optim = JuMP.Model(optimizer_with_attributes(Ipopt.Optimizer, "nlp_scaling_max_gradient"=>1.0))
    covestim = ExtendedKalmanFilter(nonlinmodel, 1:2, 0, [1, 1], I_6, I_6, I_2)
    mhe10 = MovingHorizonEstimator(
        nonlinmodel, 5, 1:2, 0, [1, 1], I_6, I_6, I_2, Inf; optim, covestim, hessian=false
    )
    @test solver_name(mhe10.optim) == "Ipopt"

    mhe14 = MovingHorizonEstimator(
        nonlinmodel, He=5, 
        gradient=AutoFiniteDiff(), 
        jacobian=AutoFiniteDiff(),
        hessian=AutoFiniteDiff()
    )
    @test mhe14.gradient == AutoFiniteDiff()
    @test mhe14.jacobian == AutoFiniteDiff()
    @test mhe14.hessian == AutoFiniteDiff()

    @test_throws ErrorException MovingHorizonEstimator(
        nonlinmodel, 5, 1:2, 0, [1, 1], I_6, I_6, I_2, Inf; optim, 
        covestim = InternalModel(nonlinmodel)
    )
    @test_throws ArgumentError MovingHorizonEstimator(
        nonlinmodel, 5, 1:2, 0, [1, 1], I_6, I_6, I_2, Inf; optim, 
        covestim = UnscentedKalmanFilter(nonlinmodel, nint_ym=[2,2])
    )
end

@testitem "MHE construction (NonLinModelDAE)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    using JuMP, Ipopt, DifferentiationInterface
    import FiniteDiff
    
    function fq!(ẋ, res, x, a, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        res[] = x[] - a[]
        return nothing
    end
    function h!(y, x, a, d, _ )
        y[] = 2 * x[] + a[] + 0.1 * d[]
    end
    p = [0.001]
    dae = NonLinModelDAE(fq!, h!, 1000.0, 1, 1, 1, 1, 1; p)

    transcription = TrapezoidalCollocation()
    mhe = MovingHorizonEstimator(dae; He=3, transcription, hessian=false)
    @test mhe.transcription isa TrapezoidalCollocation

    transcription = TrapezoidalCollocation(1, f_threads=true, h_threads=true)
    mhe2 = MovingHorizonEstimator(dae; He=3, transcription, direct=false, hessian=false)
    @test mhe2.direct == false

    mhe3 = MovingHorizonEstimator(dae, He=3, hessian=true)
    @test mhe3.transcription isa OrthogonalCollocation

    mhe_skf = MovingHorizonEstimator(dae; He=3, nint_ym=0, nint_u=0, σP_0 = [0.5], hessian=false)
    @test mhe_skf.cov.P̂_0 ≈ [0.5^2]
    @test mhe_skf.cov.invP̄ ≈ [1/(0.5^2)]
    @test mhe_skf.P̂arr_old ≈ [0.5^2]

    @test_throws ArgumentError MovingHorizonEstimator(dae, He=3, transcription=SingleShooting())
    @test_throws ArgumentError MovingHorizonEstimator(dae, He=3, transcription=MultipleShooting())

    gc_err(X̂e,     V̂e, Ŵe, Ue, Yem, De, P̄, x̄, p, ε) = [0.0] # Âe MISSING
    @test_throws ErrorException MovingHorizonEstimator(dae; He=2, gc=gc_err, nc=1)

    gc_nan(X̂e, Âe, V̂e, Ŵe, Ue, Yem, De, P̄, x̄, p, ε) = [NaN]
    @test_logs(
        (:warn, r"Calling the gc function with X̂e, Âe, V̂e, Ŵe, Ue, Yem, De, P̄, x̄, ε arguments"),
        MovingHorizonEstimator(dae; He=2, gc=gc_nan, nc=1)
    )

end

@testitem "MHE estim. & getinfo (LinModel, SS)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, ForwardDiff
    using JuMP, DAQP
    linmodel = LinModel(sys,Ts,i_u=[1,2], i_d=[3])
    linmodel = setop!(linmodel, uop=[10,50], yop=[50,30], dop=[5])

    mhe2 = MovingHorizonEstimator(linmodel, He=2)
    preparestate!(mhe2, [50, 30], [5])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(6) atol=1e-9
    @test mhe2.x̂0 ≈ zeros(6) atol=1e-9
    preparestate!(mhe2, [50, 30], [5])
    info = getinfo(mhe2)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9
    for i in 1:40
        preparestate!(mhe2, [50, 30], [5])
        updatestate!(mhe2, [11, 52], [50, 30], [5])
    end
    preparestate!(mhe2, [50, 30], [5])
    @test mhe2([5]) ≈ [50, 30] atol=1e-3
    for i in 1:40
        preparestate!(mhe2, [51, 32], [5])
        updatestate!(mhe2, [10, 50], [51, 32], [5])
    end
    preparestate!(mhe2, [51, 32], [5])
    @test mhe2([5]) ≈ [51, 32] atol=1e-3

    mhe2 = MovingHorizonEstimator(linmodel, He=2, nint_u=[1, 1], nint_ym=[0, 0], direct=false)
    preparestate!(mhe2, [50, 30], [5])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(6) atol=1e-9
    @test mhe2.x̂0 ≈ zeros(6) atol=1e-9
    info = getinfo(mhe2)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9
    for i in 1:40
        preparestate!(mhe2, [50, 30], [5])
        updatestate!(mhe2, [11, 52], [50, 30], [5])
    end
    @test mhe2([5]) ≈ [50, 30] atol=1e-2
    for i in 1:40
        preparestate!(mhe2, [51, 32], [5])
        updatestate!(mhe2, [10, 50], [51, 32], [5])
    end
    @test mhe2([5]) ≈ [51, 32] atol=1e-2

    Q̂ = diagm([1/4, 1/4, 1/4, 1/4].^2) 
    R̂ = diagm([1, 1].^2)
    optim = Model(DAQP.Optimizer)
    covestim = SteadyKalmanFilter(linmodel, 1:2, 0, 0, Q̂, R̂)
    P̂_0 = covestim.cov.P̂
    mhe3 = MovingHorizonEstimator(linmodel, 2, 1:2, 0, 0, P̂_0, Q̂, R̂; optim, covestim)
    preparestate!(mhe3, [50, 30], [5])
    x̂ = updatestate!(mhe3, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(4) atol=1e-9
    @test mhe3.x̂0 ≈ zeros(4) atol=1e-9
    preparestate!(mhe3, [50, 30], [5])
    info = getinfo(mhe3)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9
    covestim = SteadyKalmanFilter(linmodel)
    mhe3b = MovingHorizonEstimator(linmodel; He=1, σP_0=nothing, covestim)
    preparestate!(mhe3b, [50, 30], [5])
    x̂ = updatestate!(mhe3b, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(6) atol=1e-9
    @test mhe3b.x̂0 ≈ zeros(6) atol=1e-9
    @test mhe3b.cov.invP̄ ≈ inv(covestim.cov.P̂)
    preparestate!(mhe3b, [50, 30], [5])
    info = getinfo(mhe3b)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9

    linmodel3 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    mhe3 = MovingHorizonEstimator(linmodel3, He=1)
    preparestate!(mhe3, [0])
    x̂ = updatestate!(mhe3, [0], [0])
    @test x̂ ≈ [0, 0] atol=1e-3
    @test isa(x̂, Vector{Float32})

    mhe4 = MovingHorizonEstimator(linmodel, He=2, direct=true)
    @test_logs(
        (:warn, "NaN values in the MHE measurements ym: ignoring them in the objective"),
        preparestate!(mhe4, [50, NaN], [5])
    )
    @test mhe4.x̂0 ≈ zeros(6) atol=1e-9
    mhe5 = MovingHorizonEstimator(linmodel, He=2, direct=false)
    @test_logs(
        (:warn, "NaN values in the MHE measurements ym: ignoring them in the objective"),
        updatestate!(mhe5, [10, 50], [50, NaN], [5])
    )
    
end

@testitem "MHE estim. & getinfo (LinModel, MS)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, ForwardDiff
    using JuMP, DAQP
    linmodel = LinModel(sys,Ts,i_u=[1,2], i_d=[3])
    linmodel = setop!(linmodel, uop=[10,50], yop=[50,30], dop=[5])

    mhe5 = MovingHorizonEstimator(linmodel, He=2, direct=true, transcription=MultipleShooting())
    for i in 1:40
        preparestate!(mhe5, [51, 32], [5])
        updatestate!(mhe5, [10, 50], [51, 32], [5])
    end
    preparestate!(mhe5, [51, 32], [5])
    @test mhe5([5]) ≈ [51, 32] atol=1e-3

    mhe6 = MovingHorizonEstimator(linmodel, He=2, direct=false, transcription=MultipleShooting())
    for i in 1:40
        preparestate!(mhe6, [51, 32], [5])
        updatestate!(mhe6, [10, 50], [51, 32], [5])
    end
    preparestate!(mhe6, [51, 32], [5])
    @test mhe6([5]) ≈ [51, 32] atol=1e-3

end

@testitem "MHE estim. & getinfo (NonLinModel, SS)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    using JuMP, Ipopt, DifferentiationInterface, SparseMatrixColorings, SparseConnectivityTracer
    import FiniteDiff

    linmodel = LinModel(sys,Ts,i_u=[1,2], i_d=[3])
    linmodel = setop!(linmodel, uop=[10,50], yop=[50,30], dop=[5])
    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, solver=nothing, p=linmodel)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30], dop=[5])

    mhe1 = MovingHorizonEstimator(nonlinmodel, He=3, hessian=false)
    JuMP.set_attribute(mhe1.optim, "tol", 1e-7)
    preparestate!(mhe1, [50, 30], [5])
    x̂ = updatestate!(mhe1, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(6) atol=1e-9
    @test mhe1.x̂0 ≈ zeros(6) atol=1e-9
    preparestate!(mhe1, [50, 30], [5])
    @test evaloutput(mhe1, [5]) ≈ mhe1([5]) ≈ [50, 30]
    info = getinfo(mhe1)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9

    @test initstate!(mhe1, [11, 52], [50, 30], [5]) ≈ zeros(6) atol=1e-9
    @test mhe1.lastu0 ≈ [1, 2]
    setstate!(mhe1, [1,2,3,4,5,6])
    @test mhe1.x̂0 ≈ [1,2,3,4,5,6]
    for i in 1:50
        preparestate!(mhe1, [50, 30], [5])
        updatestate!(mhe1, [11, 52], [50, 30], [5])
    end
    preparestate!(mhe1, [50, 30], [5])
    @test mhe1([5]) ≈ [50, 30] atol=5e-3
    for i in 1:50
        preparestate!(mhe1, [51, 32], [5])
        updatestate!(mhe1, [10, 50], [51, 32], [5])
    end
    preparestate!(mhe1, [51, 32], [5])
    @test mhe1([5]) ≈ [51, 32] atol=5e-3

    mhe1b = MovingHorizonEstimator(nonlinmodel, He=2, nint_u=[1, 1], nint_ym=0, direct=false, hessian=false)
    JuMP.set_attribute(mhe1b.optim, "tol", 1e-7)
    preparestate!(mhe1b, [50, 30], [5])
    x̂ = updatestate!(mhe1b, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(6) atol=1e-9
    @test mhe1b.x̂0 ≈ zeros(6) atol=1e-9
    info = getinfo(mhe1b)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9

    mhe1c = MovingHorizonEstimator(nonlinmodel, He=2, direct=false, hessian=true)
    mhe1c = setconstraint!(mhe1c, v̂min = [-1000, -1000], v̂max = [1000, 1000]) # coverage of getinfo Hessian of Lagrangian
    preparestate!(mhe1c, [50, 30], [5])
    x̂ = updatestate!(mhe1c, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(6) atol=1e-9
    @test mhe1c.x̂0 ≈ zeros(6) atol=1e-9
    info = getinfo(mhe1c)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9

    @test initstate!(mhe1c, [11, 52], [50, 30], [5]) ≈ zeros(6) atol=1e-9
    @test mhe1c.lastu0 ≈ [1, 2]
    setstate!(mhe1c, [1,2,3,4,5,6])
    @test mhe1c.x̂0 ≈ [1,2,3,4,5,6]
    for i in 1:50
        preparestate!(mhe1c, [50, 30], [5])
        updatestate!(mhe1c, [11, 52], [50, 30], [5])
    end
    @test mhe1c([5]) ≈ [50, 30] atol=5e-3
    for i in 1:50
        preparestate!(mhe1c, [51, 32], [5])
        updatestate!(mhe1c, [10, 50], [51, 32], [5])
    end
    @test mhe1c([5]) ≈ [51, 32] atol=5e-3

    gc!(gc, args...) = (gc[1] = 0) #for coverage only
    mhe2 = MovingHorizonEstimator(
        nonlinmodel, He=3, transcription=MultipleShooting(), gc! = gc!, nc = 1, hessian=false
    )
    mhe2 = setconstraint!(mhe2, v̂min = [-1000, -1000], v̂max = [1000, 1000]) # for coverage only
    for i in 1:50
        preparestate!(mhe2, [50, 30], [5])
        updatestate!(mhe2, [11, 52], [50, 30], [5])
    end
    preparestate!(mhe2, [50, 30], [5])
    @test mhe2([5]) ≈ [50, 30] atol=5e-3

    Q̂ = diagm([1/4, 1/4, 1/4, 1/4].^2) 
    R̂ = diagm([1, 1].^2)
    optim = Model(Ipopt.Optimizer)
    covestim = ExtendedKalmanFilter(nonlinmodel, 1:2, 0, 0, Q̂, Q̂, R̂)
    mhe5 = MovingHorizonEstimator(nonlinmodel, 1, 1:2, 0, 0, Q̂, Q̂, R̂; optim, covestim, hessian=false)
    preparestate!(mhe5, [50, 30], [5])
    x̂ = updatestate!(mhe5, [10, 50], [50, 30], [5])
    @test x̂ ≈ zeros(4) atol=1e-9
    @test mhe5.x̂0 ≈ zeros(4) atol=1e-9
    preparestate!(mhe5, [50, 30], [5])
    @test evaloutput(mhe5, [5]) ≈ mhe5([5]) ≈ [50, 30]
    info = getinfo(mhe5)
    @test info[:x̂] ≈ x̂ atol=1e-9
    @test info[:Ŷ][end-1:end] ≈ [50, 30] atol=1e-9 
    
    @test_nowarn ModelPredictiveControl.info2debugstr(info)
    @test_throws ErrorException setstate!(mhe1, [1,2,3,4,5,6], diagm(.1:.1:.6))

    # coverage of the branch with error termination status (with an infeasible problem):
    mhe_infeas = MovingHorizonEstimator(nonlinmodel, He=1, Cwt=Inf, hessian=false)
    mhe_infeas = setconstraint!(mhe_infeas, v̂min=[1, 1], v̂max=[-1, -1]) 
    @test_logs(
        (:error, "MHE terminated without solution: estimation in open-loop "*
                 "(more info in debug log)"), 
        preparestate!(mhe_infeas, [0, 0], [0])
    )

    gradient, jacobian, hessian = AutoFiniteDiff(), AutoFiniteDiff(), AutoFiniteDiff()

    mhe8 = MovingHorizonEstimator(nonlinmodel; He=2, gradient, jacobian, hessian)
    @test mhe8.gradient isa AutoFiniteDiff
    @test mhe8.jacobian isa AutoFiniteDiff
    @test mhe8.hessian isa AutoFiniteDiff 
    x̂ = preparestate!(mhe8, [50, 30], [5])
    @test x̂ ≈ zeros(6) atol=1e-6
    updatestate!(mhe8, [10, 50], [50, 30], [5])
    @test_logs(
        (:warn, "NaN values in the MHE measurements ym: ignoring them in the objective"),
        preparestate!(mhe8, [50, NaN], [5])
    )
    @test mhe8.x̂0 ≈ zeros(6) atol=1e-6

    function f!(ẋ, x, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        return nothing
    end
    function h!(y, x, d, _ )
        y[] = x[] + 0.1 * d[]
    end
    p = [0.001]
    model = NonLinModel(f!, h!, 1000.0, 1, 1, 1, 1; p)
    transcription = SingleShooting(1)
    mhe_foh = MovingHorizonEstimator(model; He=3, transcription, hessian=false)
    @test mhe_foh.transcription.h == 1
    for i in 1:50
        preparestate!(mhe_foh, [1.5], [0.0])
        updatestate!(mhe_foh, [0.0], [1.5], [0.0])
    end
    x̂ = preparestate!(mhe_foh, [1.5], [0.0])
    @test mhe_foh([0.0]) ≈ [1.5]
    info = getinfo(mhe_foh)
    @test info[:x̂] ≈ x̂

end

@testitem "MHE estim. & getinfo (NonLinModel, MS)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, ForwardDiff
    using JuMP, Ipopt, DifferentiationInterface, SparseMatrixColorings, SparseConnectivityTracer
    import ForwardDiff

    linmodel = LinModel(sys,Ts,i_u=[1,2], i_d=[3])
    linmodel = setop!(linmodel, uop=[10,50], yop=[50,30], dop=[5])
    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, solver=nothing, p=linmodel)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30], dop=[5])

    mhe3 = MovingHorizonEstimator(
        nonlinmodel, He=3, direct=false, transcription=MultipleShooting(f_threads=true), hessian=false
    )
    for i in 1:50
        preparestate!(mhe3, [50, 30], [5])
        updatestate!(mhe3, [11, 52], [50, 30], [5])
    end
    preparestate!(mhe3, [50, 30], [5])
    @test mhe3([5]) ≈ [50, 30] atol=5e-3
    initstate!(mhe3, [10, 50], [50, 30], [5])
    setstate!(mhe3, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    preparestate!(mhe3, [50, 30], [5])
    updatestate!(mhe3, [10, 50], [50, 30], [5])
    info = getinfo(mhe3) # test getinfo when Nk<He 
    @test info[:Ŵ] ≈ [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    @test info[:V̂] ≈ [0.0, 0.0]

    function f!(ẋ, x, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        return nothing
    end
    function h!(y, x, d, _ )
        y[] = x[] + 0.1 * d[]
    end
    p = [0.001]
    model = NonLinModel(f!, h!, 1000.0, 1, 1, 1, 1; p)
    transcription = MultipleShooting(1)
    mhe_foh = MovingHorizonEstimator(model; He=3, direct=false, transcription, hessian=false)
    preparestate!(mhe_foh, [0.0], [0.0])
    x̂ = updatestate!(mhe_foh, [1.0], [0.0], [0.0])
    info = getinfo(mhe_foh)
    @test mhe_foh.transcription.h == 1
    @test info[:x̂] ≈ x̂
end

@testitem "MHE estim. & getinfo (NonLinModel, TC)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, ForwardDiff
    using JuMP, Ipopt, DifferentiationInterface, SparseMatrixColorings, SparseConnectivityTracer
    import ForwardDiff

    f! = (ẋ,x,u,_,_) -> ẋ .= -0.001x .+ u 
    h! = (y,x,_,_)   -> y .= x 
    nonlinmodel_c = NonLinModel(f!, h!, 500, 1, 1, 1)

    transcription = TrapezoidalCollocation(f_threads=true, h_threads=false)
    mhe6 = MovingHorizonEstimator(
        nonlinmodel_c; He=3, direct=false, transcription, hessian=false
    )
    for i in 1:50
        preparestate!(mhe6, [13])
        updatestate!(mhe6, [-6], [13])
    end
    preparestate!(mhe6, [13])
    @test mhe6() ≈ [13] atol=5e-3

    ##### # h=1 & f_threads=false options test the branch with the reuse of k̇1 from prev. iter:
    transcription = TrapezoidalCollocation(1, f_threads=false, h_threads=true)
    mhe7 = MovingHorizonEstimator(
        nonlinmodel_c; He=3, direct=true, transcription, hessian=false
    )
    for i in 1:50
        preparestate!(mhe7, [13])
        updatestate!(mhe7, [-6], [13])
    end
    preparestate!(mhe7, [13])
    @test mhe7() ≈ [13] atol=5e-3
    initstate!(mhe7, [0.0], [0.0])
    setstate!(mhe7, [0.0, 0.0])
    preparestate!(mhe7, [0.0])
    info = getinfo(mhe7) # test getinfo when Nk<He 
    @test info[:Ŵ] ≈ [0.0, 0.0]
    @test info[:V̂] ≈ [0.0]
end

@testitem "MHE estim. & getinfo (NonLinModel, OC)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, ForwardDiff
    using JuMP, Ipopt, DifferentiationInterface, SparseMatrixColorings, SparseConnectivityTracer
    import ForwardDiff

    f! = (ẋ,x,u,_,_) -> ẋ .= -0.001x .+ u 
    h! = (y,x,_,_)   -> y .= x 
    nonlinmodel_c = NonLinModel(f!, h!, 500, 1, 1, 1)

    transcription = OrthogonalCollocation(f_threads=true, h_threads=true)
    mhe10 = MovingHorizonEstimator(
        nonlinmodel_c; He=3, direct=false, transcription, hessian=false
    )
    for i in 1:50
        preparestate!(mhe10, [13])
        updatestate!(mhe10, [-6], [13])
    end
    preparestate!(mhe10, [13])
    @test mhe10() ≈ [13] atol=5e-3  

    transcription = OrthogonalCollocation(1, 2, roots=:gausslegendre)
    mhe11 = MovingHorizonEstimator(
        nonlinmodel_c; He=3, direct=true, transcription, hessian=false
    )
    for i in 1:50
        preparestate!(mhe11, [13])
        updatestate!(mhe11, [-6], [13])
    end
    preparestate!(mhe11, [13])
    @test mhe11() ≈ [13] atol=5e-3
end

@testitem "MHE estim. & getinfo (NonLinModelDAE, TC)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, ForwardDiff
    using JuMP, Ipopt, DifferentiationInterface, SparseMatrixColorings, SparseConnectivityTracer
    import ForwardDiff

    function fq!(ẋ, res, x, a, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        res[] = x[] - a[]
        return nothing
    end
    function h!(y, x, a, d, _ )
        y[] = 2 * x[] + a[] + 0.1 * d[]
    end
    p = [0.001]
    as_0, xs_0 = [-1.0], [1.0]
    dae = NonLinModelDAE(fq!, h!, 1000.0, 1, 1, 1, 1, 1; p, xs_0, as_0)

    transcription = TrapezoidalCollocation(f_threads=true, h_threads=false)
    mhe = MovingHorizonEstimator(dae; He=2, transcription, hessian=true)
    preparestate!(mhe, [0.0], [0.0])
    x̂ = updatestate!(mhe, [0.0], [0.0], [0.0])
    @test x̂ ≈ zeros(mhe.nx̂) atol=1e-5
    @test mhe.x̂0 ≈ zeros(mhe.nx̂) atol=1e-5
    preparestate!(mhe, [0], [0])
    info = getinfo(mhe)
    @test info[:x̂] ≈ x̂ atol=1e-5
    @test info[:xhat] ≈ x̂ atol=1e-5
    @test info[:Ŷ][end] ≈ 0 atol=1e-5
    @test info[:â] ≈ [0.0] atol=1e-5
    @test info[:ahat] ≈ [0.0] atol=1e-5
    for i in 1:40
        preparestate!(mhe, [0], [0])
        updatestate!(mhe, [3.0], [0], [0])
    end
    preparestate!(mhe, [0], [0])
    @test mhe([0]) ≈ [0] atol=1e-3
    for i in 1:40
        preparestate!(mhe, [7.0], [0])
        updatestate!(mhe, [0], [7.0], [0])
    end
    preparestate!(mhe, [7.0], [0])
    @test mhe([0]) ≈ [7.0] atol=1e-3

    # h=1 & f_threads=false options test the branch with reuse of k̇ & q from prev. iter:
    transcription = TrapezoidalCollocation(1, f_threads=false, h_threads=true)
    mhe2 = MovingHorizonEstimator(dae; He=2, Cwt=1e4, direct=false, transcription, hessian=false)
    preparestate!(mhe2, [0.0], [0.0])
    x̂ = updatestate!(mhe2, [0.0], [0.0], [0.0])
    @test x̂ ≈ zeros(mhe2.nx̂) atol=1e-3
    @test mhe2.x̂0 ≈ zeros(mhe2.nx̂) atol=1e-3
    initstate!(mhe2, [0], [0], [0])
    @test mhe2.Z̃[2:2] ≈ mhe2.Z̃[4:4] ≈ mhe2.Z̃[6:6] ≈ xs_0           # xd in X̂0
    @test mhe2.Z̃[3:3] ≈ mhe2.Z̃[5:5] ≈ mhe2.Z̃[7:7] ≈ [0.0]          # xs in X̂0
    @test mhe2.Z̃[8:8] ≈ mhe2.Z̃[9:9] ≈ mhe2.Z̃[10:10] ≈ as_0         # â0 in Â0
    @test mhe2.Z̃[11:11] ≈ mhe2.Z̃[12:12] ≈ as_0                     # a⁺ in Ā
end

@testitem "MHE estim. & getinfo (NonLinModelDAE, OC)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra, ForwardDiff
    using JuMP, Ipopt, DifferentiationInterface, SparseMatrixColorings, SparseConnectivityTracer
    import ForwardDiff

    function fq!(ẋ, res, x, a, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        res[] = x[] - a[]
        return nothing
    end
    function h!(y, x, a, d, _ )
        y[] = 2 * x[] + a[] + 0.1 * d[]
    end
    p = [0.001]
    as_0, xs_0 = [-0.01], [0.01]
    dae = NonLinModelDAE(fq!, h!, 1000.0, 1, 1, 1, 1, 1; p, xs_0, as_0)

    no, roots = 3, :gausslegendre
    transcription = OrthogonalCollocation(0, no; roots, f_threads=true, h_threads=false)
    mhe = MovingHorizonEstimator(dae; He=2, transcription, hessian=true)
    preparestate!(mhe, [0.0], [0.0])
    x̂ = updatestate!(mhe, [0.0], [0.0], [0.0])
    @test x̂ ≈ zeros(mhe.nx̂) atol=1e-5
    @test mhe.x̂0 ≈ zeros(mhe.nx̂) atol=1e-5
    preparestate!(mhe, [0], [0])
    info = getinfo(mhe)
    @test info[:x̂] ≈ x̂ atol=1e-5
    @test info[:Ŷ][end] ≈ 0 atol=1e-5
    for i in 1:40
        preparestate!(mhe, [0], [0])
        updatestate!(mhe, [3.0], [0], [0])
    end
    preparestate!(mhe, [0], [0])
    @test mhe([0]) ≈ [0] atol=5e-3
    for i in 1:40
        preparestate!(mhe, [7.0], [0])
        updatestate!(mhe, [0], [7.0], [0])
    end
    preparestate!(mhe, [7.0], [0])
    @test mhe([0]) ≈ [7.0] atol=5e-3

    no, roots = 2, :gaussradau
    transcription = OrthogonalCollocation(1, no; roots, f_threads=false, h_threads=true)
    mhe2 = MovingHorizonEstimator(dae; He=2, Cwt=1e4, direct=false, transcription, hessian=false)
    preparestate!(mhe2, [0.0], [0.0])
    x̂ = updatestate!(mhe2, [0.0], [0.0], [0.0])
    @test x̂ ≈ zeros(mhe2.nx̂) atol=1e-5
    @test mhe2.x̂0 ≈ zeros(mhe2.nx̂) atol=1e-5
    initstate!(mhe2, [0], [0], [0])
    @test mhe2.Z̃[2:2] ≈ mhe2.Z̃[4:4] ≈ mhe2.Z̃[6:6] ≈ xs_0    # xd in X̂0
    @test mhe2.Z̃[3:3] ≈ mhe2.Z̃[5:5] ≈ mhe2.Z̃[7:7] ≈ [0.0]   # xs in X̂0
    @test mhe2.Z̃[8:8] ≈ mhe2.Z̃[9:9] ≈ mhe2.Z̃[10:10] ≈ as_0  # â0 in Â0
    @test mhe2.Z̃[11:11] ≈ mhe2.Z̃[12:12] ≈ xs_0              # xd in 1st k̄
    @test mhe2.Z̃[13:13] ≈ mhe2.Z̃[14:14] ≈ xs_0              # xd in 2nd k̄
    @test mhe2.Z̃[15:15] ≈ mhe2.Z̃[16:16] ≈ as_0              # a  in 1st ā
    @test mhe2.Z̃[17:17] ≈ mhe2.Z̃[18:18] ≈ as_0              # a  in 2nd ā
end

@testitem "MHE estim. with unfilled window" setup=[SetupMPCtests] begin
    f(x,u,_,_) = 0.5x + u
    h(x,_,_) = x
    model = NonLinModel(f, h, 10.0, 1, 1, 1, solver=nothing)
    mhe1 = MovingHorizonEstimator(model, nint_u=[1], He=3, direct=true, hessian=false)
    for i = 1:40
        y = model()
        x̂ = preparestate!(mhe1, y)
        updatestate!(mhe1, [0.0], y)
        updatestate!(model, [0.1])
    end
    preparestate!(mhe1, model())
    @test mhe1() ≈ model() atol = 1e-6
    model = NonLinModel(f, h, 10.0, 1, 1, 1, solver=nothing)
    mhe2 = MovingHorizonEstimator(model, nint_u=[1], He=3, direct=false, hessian=false)
    for i = 1:40
        y = model()
        x̂ = preparestate!(mhe2, y)
        updatestate!(mhe2, [0.0], y)
        updatestate!(model, [0.1])
    end
    preparestate!(mhe2, model())
    @test mhe2() ≈ model() atol = 1e-6
    
end

@testitem "MHE fallbacks for arrival covariance" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2], i_d=[3]), uop=[10,50], yop=[50,30], dop=[5])
    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, p=linmodel, solver=nothing)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30], dop=[5])
    mhe = MovingHorizonEstimator(nonlinmodel, nint_ym=0, He=1, hessian=false)
    preparestate!(mhe, [50, 30], [5])
    updatestate!(mhe, [10, 50], [50, 30], [5])
    mhe.P̂arr_old[1, 1] = -1e-3 # negative eigenvalue to trigger fallback
    P̂arr_old_copy = deepcopy(mhe.P̂arr_old)
    invP̄_copy = deepcopy(mhe.cov.invP̄)
    @test_logs(
        (:error, "Arrival covariance P̄ is not positive definite: keeping the old one"), 
        preparestate!(mhe, [50, 30], [5])
    )
    @test mhe.P̂arr_old ≈ P̂arr_old_copy
    @test mhe.cov.invP̄ ≈ invP̄_copy
    @test_logs(
        (:error, "Arrival covariance P̄ is not positive definite: keeping the old one"), 
        updatestate!(mhe, [10, 50], [50, 30], [5])
    )
    @test mhe.P̂arr_old ≈ P̂arr_old_copy
    @test mhe.cov.invP̄ ≈ invP̄_copy
    @test_logs(
        (:error, "Arrival covariance P̄ is not invertible: keeping the old one"), 
        ModelPredictiveControl.invert_cov!(mhe, mhe.covestim)
    )
    mhe.P̂arr_old[1, 1] = Inf # Inf to trigger fallback
    P̂arr_old_copy = deepcopy(mhe.P̂arr_old)
    invP̄_copy = deepcopy(mhe.cov.invP̄)
    @test_logs(
        (:error, "Arrival covariance P̄ is not finite: keeping the old one"), 
        preparestate!(mhe, [50, 30], [5])
    )
    @test mhe.P̂arr_old ≈ P̂arr_old_copy
    @test mhe.cov.invP̄ ≈ invP̄_copy
    @test_logs(
        (:error, "Arrival covariance P̄ is not finite: keeping the old one"), 
        updatestate!(mhe, [10, 50], [50, 30], [5])   
    )
    @test mhe.P̂arr_old ≈ P̂arr_old_copy
    @test mhe.cov.invP̄ ≈ invP̄_copy
end

@testitem "MHE set constraints" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10,50], yop=[50,30])
    mhe1 = MovingHorizonEstimator(linmodel, He=1, nint_ym=0, Cwt=1e3)
    setconstraint!(mhe1, x̂min=[-51,-52], x̂max=[53,54])
    @test mhe1.con.X̂0min ≈ [-51,-52]
    @test mhe1.con.X̂0max ≈ [53,54]
    @test mhe1.con.x̂0min ≈ [-51,-52]
    @test mhe1.con.x̂0max ≈ [53,54]
    setconstraint!(mhe1, ŵmin=[-55,-56], ŵmax=[57,58])
    @test mhe1.con.Ŵmin ≈ [-55,-56]
    @test mhe1.con.Ŵmax ≈ [57,58]
    setconstraint!(mhe1, v̂min=[-59,-60], v̂max=[61,62])
    @test mhe1.con.V̂min ≈ [-59,-60]
    @test mhe1.con.V̂max ≈ [61,62]
    setconstraint!(mhe1, c_x̂min=[0.01,0.02], c_x̂max=[0.03,0.04])
    @test -mhe1.con.A_X̂min[:, begin] ≈ [0.01, 0.02]
    @test -mhe1.con.A_X̂max[:, begin] ≈ [0.03,0.04]
    @test -mhe1.con.A_x̂min[:, begin] ≈ [0.01,0.02]
    @test -mhe1.con.A_x̂max[:, begin] ≈ [0.03,0.04]
    setconstraint!(mhe1, c_ŵmin=[0.05,0.06], c_ŵmax=[0.07,0.08])
    @test -mhe1.con.A_Ŵmin[:, begin] ≈ [0.05, 0.06]
    @test -mhe1.con.A_Ŵmax[:, begin] ≈ [0.07,0.08]
    setconstraint!(mhe1, c_v̂min=[0.09,0.10], c_v̂max=[0.11,0.12])
    @test -mhe1.con.A_V̂min[:, begin] ≈ [0.09, 0.10]
    @test -mhe1.con.A_V̂max[:, begin] ≈ [0.11,0.12]

    mhe2 = MovingHorizonEstimator(linmodel, He=4, nint_ym=0, Cwt=1e3)
    setconstraint!(mhe2, X̂min=-1(1:10), X̂max=1(1:10))
    @test mhe2.con.X̂0min ≈ -1(3:10)
    @test mhe2.con.X̂0max ≈ 1(3:10)
    @test mhe2.con.x̂0min ≈ -1(1:2)
    @test mhe2.con.x̂0max ≈ 1(1:2)
    setconstraint!(mhe2, Ŵmin=-1(11:18), Ŵmax=1(11:18))
    @test mhe2.con.Ŵmin ≈ -1(11:18)
    @test mhe2.con.Ŵmax ≈ 1(11:18)
    setconstraint!(mhe2, V̂min=-1(31:38), V̂max=1(31:38))
    @test mhe2.con.V̂min ≈ -1(31:38)
    @test mhe2.con.V̂max ≈ 1(31:38)
    setconstraint!(mhe2, C_x̂min=0.01(1:10), C_x̂max=0.02(1:10))
    @test -mhe2.con.A_X̂min[:, begin] ≈ 0.01(3:10)
    @test -mhe2.con.A_X̂max[:, begin] ≈ 0.02(3:10)
    @test -mhe2.con.A_x̂min[:, begin] ≈ 0.01(1:2)
    @test -mhe2.con.A_x̂max[:, begin] ≈ 0.02(1:2)
    setconstraint!(mhe2, C_ŵmin=0.03(11:18), C_ŵmax=0.04(11:18))
    @test -mhe2.con.A_Ŵmin[:, begin] ≈ 0.03(11:18)
    @test -mhe2.con.A_Ŵmax[:, begin] ≈ 0.04(11:18)
    setconstraint!(mhe2, C_v̂min=0.05(31:38), C_v̂max=0.06(31:38))
    @test -mhe2.con.A_V̂min[:, begin] ≈ 0.05(31:38)
    @test -mhe2.con.A_V̂max[:, begin] ≈ 0.06(31:38)

    f(x,u,d,model) = model.A*x + model.Bu*u
    h(x,d,model)   = model.C*x 
    nonlinmodel = NonLinModel(f, h, Ts, 2, 2, 2, p=linmodel, solver=nothing)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30])

    mhe3 = MovingHorizonEstimator(nonlinmodel, He=4, nint_ym=0, Cwt=1e3, hessian=false)
    setconstraint!(mhe3, C_x̂min=0.01(1:10), C_x̂max=0.02(1:10))
    @test mhe3.con.C_x̂min ≈ 0.01(3:10)
    @test mhe3.con.C_x̂max ≈ 0.02(3:10)
    setconstraint!(mhe3, C_v̂min=0.03(11:18), C_v̂max=0.04(11:18))
    @test mhe3.con.C_v̂min ≈ 0.03(11:18)
    @test mhe3.con.C_v̂max ≈ 0.04(11:18)

    mhe4 = MovingHorizonEstimator(nonlinmodel, He=4, nint_ym=0, transcription=MultipleShooting(), hessian=false)
    setconstraint!(mhe4, X̂min=-0.1(1:10), X̂max=0.1(1:10))
    @test mhe4.con.Z̃min[1:10] ≈ -0.1(1:10)
    @test mhe4.con.Z̃max[1:10] ≈  0.1(1:10)

    @test_throws DimensionMismatch setconstraint!(mhe2, x̂min=[-1])
    @test_throws DimensionMismatch setconstraint!(mhe2, x̂max=[+1])
    @test_throws DimensionMismatch setconstraint!(mhe2, âmin=[-1])
    @test_throws DimensionMismatch setconstraint!(mhe2, âmax=[+1])
    @test_throws DimensionMismatch setconstraint!(mhe2, ŵmin=[-1])
    @test_throws DimensionMismatch setconstraint!(mhe2, ŵmax=[+1])
    @test_throws DimensionMismatch setconstraint!(mhe2, v̂min=[-1])
    @test_throws DimensionMismatch setconstraint!(mhe2, v̂max=[+1])
    @test_throws DimensionMismatch setconstraint!(mhe2, c_x̂min=[+2])
    @test_throws DimensionMismatch setconstraint!(mhe2, c_x̂max=[+1])
    @test_throws DimensionMismatch setconstraint!(mhe2, c_ŵmin=[+2])
    @test_throws DimensionMismatch setconstraint!(mhe2, c_ŵmax=[+1])
    @test_throws DimensionMismatch setconstraint!(mhe2, c_v̂min=[+2])
    @test_throws DimensionMismatch setconstraint!(mhe2, c_v̂max=[+1])

    preparestate!(mhe1, [50, 30])
    updatestate!(mhe1, [10, 50], [50, 30])
    @test_throws ErrorException setconstraint!(mhe1, x̂min=[-Inf,-Inf])
    @test_throws ErrorException setconstraint!(mhe1, x̂max=[+Inf,+Inf])
    @test_throws ErrorException setconstraint!(mhe1, ŵmin=[-Inf,-Inf])
    @test_throws ErrorException setconstraint!(mhe1, ŵmax=[+Inf,+Inf])
    @test_throws ErrorException setconstraint!(mhe1, v̂min=[-Inf,-Inf])
    @test_throws ErrorException setconstraint!(mhe1, v̂max=[+Inf,+Inf])
    @test_throws ErrorException setconstraint!(mhe1, c_x̂min=[100,100])
    @test_throws ErrorException setconstraint!(mhe1, c_x̂max=[200,200])
    @test_throws ErrorException setconstraint!(mhe1, c_ŵmin=[300,300])
    @test_throws ErrorException setconstraint!(mhe1, c_ŵmax=[400,400])
    @test_throws ErrorException setconstraint!(mhe1, c_v̂min=[500,500])
    @test_throws ErrorException setconstraint!(mhe1, c_v̂max=[600,600])

    mhe4 = MovingHorizonEstimator(nonlinmodel, He=1, nint_ym=0, Cwt=Inf, hessian=false)
    @test_throws ArgumentError setconstraint!(mhe4, c_x̂min=[1,1])
    @test_throws ArgumentError setconstraint!(mhe4, c_x̂max=[1,1])
    @test_throws ArgumentError setconstraint!(mhe4, c_ŵmin=[1,1])
    @test_throws ArgumentError setconstraint!(mhe4, c_ŵmax=[1,1])
    @test_throws ArgumentError setconstraint!(mhe4, c_v̂min=[1,1])
    @test_throws ArgumentError setconstraint!(mhe4, c_v̂max=[1,1])
end

@testitem "MHE constraint violation (LinModel)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10,50], yop=[50,30])
    mhe_soft = MovingHorizonEstimator(linmodel, He=1, nint_ym=0, Cwt=1e5)

    setconstraint!(mhe_soft, x̂min=[-100,-100], x̂max=[100,100])
    setconstraint!(mhe_soft, ŵmin=[-100,-100], ŵmax=[100,100])
    setconstraint!(mhe_soft, v̂min=[-100,-100], v̂max=[100,100])

    # activating all soft constraints to ensure that they work as intended:
    setconstraint!(mhe_soft, c_x̂min=[1, 1], c_x̂max=[1, 1])
    setconstraint!(mhe_soft, c_ŵmin=[0.1, 0.1], c_ŵmax=[0.1, 0.1])
    setconstraint!(mhe_soft, c_v̂min=[1, 1], c_v̂max=[1, 1])

    mhe_hard = MovingHorizonEstimator(linmodel, He=1, nint_ym=0, Cwt=Inf)

    setconstraint!(mhe_hard, x̂min=[-100,-100], x̂max=[100,100])
    setconstraint!(mhe_hard, ŵmin=[-100,-100], ŵmax=[100,100])
    setconstraint!(mhe_hard, v̂min=[-100,-100], v̂max=[100,100])

    function test_bound_violation(mhe)
        setconstraint!(mhe, x̂min=[1,1], x̂max=[100,100])
        preparestate!(mhe, [50, 30])
        x̂ = updatestate!(mhe, [10, 50], [50, 30])
        @test x̂ ≈ [1, 1] atol=5e-2

        setconstraint!(mhe, x̂min=[-100,-100], x̂max=[-1,-1])
        preparestate!(mhe, [50, 30])
        x̂ = updatestate!(mhe, [10, 50], [50, 30])
        @test x̂ ≈ [-1, -1] atol=5e-2

        setconstraint!(mhe, x̂min=[-100,-100], x̂max=[100,100])
        setconstraint!(mhe, ŵmin=[-100,-100], ŵmax=[100,100])
        setconstraint!(mhe, v̂min=[-100,-100], v̂max=[100,100])

        setconstraint!(mhe, ŵmin=[1,1], ŵmax=[100,100])
        preparestate!(mhe, [50, 30])
        x̂ = updatestate!(mhe, [10, 50], [50, 30])
        @test getinfo(mhe)[:Ŵ] ≈ [1,1] atol=5e-2

        setconstraint!(mhe, ŵmin=[-100,-100], ŵmax=[-1,-1])
        preparestate!(mhe, [50, 30])
        x̂ = updatestate!(mhe, [10, 50], [50, 30])
        @test getinfo(mhe)[:Ŵ] ≈ [-1,-1] atol=5e-2

        setconstraint!(mhe, x̂min=[-100,-100], x̂max=[100,100])
        setconstraint!(mhe, ŵmin=[-100,-100], ŵmax=[100,100])
        setconstraint!(mhe, v̂min=[-100,-100], v̂max=[100,100])

        setconstraint!(mhe, v̂min=[1,1], v̂max=[100,100])
        preparestate!(mhe, [50, 30])
        x̂ = updatestate!(mhe, [10, 50], [50, 30])
        info = getinfo(mhe)
        @test info[:V̂] ≈ [1,1] atol=5e-2

        setconstraint!(mhe, v̂min=[-100,-100], v̂max=[-1,-1])
        preparestate!(mhe, [50, 30])
        x̂ = updatestate!(mhe, [10, 50], [50, 30])
        info = getinfo(mhe)
        @test info[:V̂] ≈ [-1,-1] atol=5e-2
    end
    test_bound_violation(mhe_soft)
    test_bound_violation(mhe_hard)

    linmodel2 = LinModel(sys, Ts, i_u=[1,2], i_d=[3])
    linmodel2 = setop!(linmodel2, uop=[10,50], yop=[50,30], dop=[5])
    function gclv!(LHS, X̂e, _, _, _, _, _, _, _, _, nx̂, _ )
        nc_Nk = length(X̂e) ÷ nx̂
        LHS .= 0 # for when Nk < He, fill unused values with 0s
        for i in 1:nc_Nk
            LHS[i] = 0.5 - X̂e[(i-1)*nx̂ + 1]  # First state >= 0.5
        end
        return nothing
    end
    nx̂ = linmodel2.nx
    nc = 6
    mhe = MovingHorizonEstimator(linmodel2, He=5, gc=gclv!, nc=nc, nint_ym=0, p=nx̂)
    preparestate!(mhe, [50, 30], [5])
    x̂ = updatestate!(mhe, [10, 50], [50, 30], [5])
    @test x̂[1] ≈ 0.5 atol = 5e-2

    function gcln!(LHS, _, _, _, Ŵe, _, _, _, _,_, nx̂, _)
            LHS .= Ŵe[1:nx̂]
        return nothing
    end
    nx̂ = linmodel2.nx
    nc = linmodel2.nx
    mhe = MovingHorizonEstimator(linmodel2, He=1, gc=gcln!, nc=nc, nint_ym=0, direct=false, p=nx̂)
    preparestate!(mhe, [50, 30], [5])
    x̂ = updatestate!(mhe, [10, 50], [50, 30], [5])
    @test getinfo(mhe)[:Ŵ] ≈ zeros(nx̂) atol=5e-2
end

@testitem "MHE constraint violation (NonLinModel)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_u=[1,2]), uop=[10,50], yop=[50,30])

    f = (x,u,_,model) -> model.A*x + model.Bu*u
    h = (x,_,model)   -> model.C*x
    nonlinmodel = NonLinModel(f, h, Ts, 2, 2, 2, p=linmodel, solver=nothing)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30])
    mhe2 = MovingHorizonEstimator(nonlinmodel, He=1, nint_ym=0, hessian=false)

    setconstraint!(mhe2, x̂min=[-100,-100], x̂max=[100,100])
    setconstraint!(mhe2, ŵmin=[-100,-100], ŵmax=[100,100])
    setconstraint!(mhe2, v̂min=[-100,-100], v̂max=[100,100])

    setconstraint!(mhe2, x̂min=[1,1], x̂max=[100,100])
    preparestate!(mhe2, [50, 30])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30])
    @test x̂ ≈ [1, 1] atol=5e-2

    setconstraint!(mhe2, x̂min=[-100,-100], x̂max=[-1,-1])
    preparestate!(mhe2, [50, 30])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30])
    @test x̂ ≈ [-1, -1] atol=5e-2

    setconstraint!(mhe2, x̂min=[-100,-100], x̂max=[100,100])
    setconstraint!(mhe2, ŵmin=[-100,-100], ŵmax=[100,100])
    setconstraint!(mhe2, v̂min=[-100,-100], v̂max=[100,100])

    setconstraint!(mhe2, ŵmin=[1,1], ŵmax=[100,100])
    preparestate!(mhe2, [50, 30])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30])
    @test getinfo(mhe2)[:Ŵ] ≈ [1,1] atol=5e-2

    setconstraint!(mhe2, ŵmin=[-100,-100], ŵmax=[-1,-1])
    preparestate!(mhe2, [50, 30])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30])
    @test getinfo(mhe2)[:Ŵ] ≈ [-1,-1] atol=5e-2

    setconstraint!(mhe2, x̂min=[-100,-100], x̂max=[100,100])
    setconstraint!(mhe2, ŵmin=[-100,-100], ŵmax=[100,100])
    setconstraint!(mhe2, v̂min=[-100,-100], v̂max=[100,100])

    setconstraint!(mhe2, v̂min=[1,1], v̂max=[100,100])
    preparestate!(mhe2, [50, 30])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30])
    info = getinfo(mhe2)
    @test info[:V̂] ≈ [1,1] atol=5e-2

    setconstraint!(mhe2, v̂min=[-100,-100], v̂max=[-1,-1])
    preparestate!(mhe2, [50, 30])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30])
    info = getinfo(mhe2)
    @test info[:V̂] ≈ [-1,-1] atol=5e-2

    linmodel2 = LinModel(sys, Ts, i_u=[1,2], i_d=[3])
    linmodel2 = setop!(linmodel2, uop=[10,50], yop=[50,30], dop=[5])

    f = (x,u,d,model) -> model.A*x + model.Bu*u + model.Bd*d
    h = (x,d,model)   -> model.C*x + model.Dd*d
    nonlinmodel2 = NonLinModel(f, h, Ts, 2, 4, 2, 1, solver=nothing, p=linmodel2)
    nonlinmodel2 = setop!(nonlinmodel2, uop=[10,50], yop=[50,30], dop=[5])
    function gcnlv!(LHS, X̂e, _, _, _, _, _, _, _, _, nx̂, _)
        nc_Nk = length(X̂e) ÷ nx̂
        LHS .= 0 # for when Nk < He, fill unused values with 0s
        for i in 1:nc_Nk
            LHS[i] = 0.5 - X̂e[(i-1)*nx̂ + 1]  # First state >= 0.5
        end
        return nothing
    end
    nc = 2
    nx̂ = nonlinmodel2.nx
    mhe2 = MovingHorizonEstimator(nonlinmodel2, He=1, gc=gcnlv!, nc=nc, nint_ym=0, p=nx̂, hessian=false)
    preparestate!(mhe2, [50, 30], [5])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30], [5])
    @test x̂[1] ≈ 0.5 atol = 5e-2

    function gclnl!(LHS, _, _, _, Ŵe, _, _, _, _,_, nx̂, _)
            LHS .= Ŵe[1:nx̂]
        return nothing
    end
    nx̂ = nonlinmodel2.nx
    nc = nonlinmodel2.nx
    mhe2 = MovingHorizonEstimator(nonlinmodel2, He=1, gc=gclnl!, nc=nc, nint_ym=0, p=nx̂, hessian=false)
    preparestate!(mhe2, [50, 30], [5])
    x̂ = updatestate!(mhe2, [10, 50], [50, 30], [5])
    @test getinfo(mhe2)[:Ŵ] ≈ zeros(nx̂) atol=5e-2
end

@testitem "MHE constraint violation (NonLinModelDAE)" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra

    function fq!(ẋ, res, x, a, u, d, p)
        ẋ[] = -p[] * (x[] - 0.2 * u[] - 0.2 * d[])
        res[] = x[] - a[]
        return nothing
    end
    function h!(y, x, a, d, _ )
        y[] = 2 * x[] + a[] + 0.1 * d[]
    end
    p = [0.001]
    as_0, xs_0 = [-1.0], [1.0]
    dae = NonLinModelDAE(fq!, h!, 1000.0, 1, 1, 1, 1, 1; p, xs_0, as_0)

    transcription = TrapezoidalCollocation()
    mhe2 = MovingHorizonEstimator(dae, He=1, nint_ym=0; transcription, hessian=false)

    setconstraint!(mhe2, âmin=[1], âmax=[100])
    preparestate!(mhe2, [0.0], [0.0])
    updatestate!(mhe2, [10.0], [0.0], [0.0])
    
    info = getinfo(mhe2)
    @test info[:â] ≈ [1.0] atol=5e-2

    setconstraint!(mhe2, âmin=[-100], âmax=[-1])
    preparestate!(mhe2, [0.0], [0.0])
    updatestate!(mhe2, [10.0], [0.0], [0.0])

    info = getinfo(mhe2)
    @test info[:â] ≈ [-1.0] atol=5e-2

    transcription = OrthogonalCollocation(0, 2, roots=:gausslegendre)
    mhe3 = MovingHorizonEstimator(dae; He=1, nint_ym=0, Cwt=1e4, transcription, hessian=false)

    setconstraint!(mhe3, c_âmin=[1], c_âmax=[1])

    setconstraint!(mhe3, âmin=[1], âmax=[100])
    preparestate!(mhe3, [0.0], [0.0])
    updatestate!(mhe3, [10.0], [0.0], [0.0])
    
    info = getinfo(mhe3)
    @test info[:â] ≈ [1.0] atol=5e-2

    setconstraint!(mhe3, âmin=[-100], âmax=[-1])
    preparestate!(mhe3, [0.0], [0.0])
    updatestate!(mhe3, [10.0], [0.0], [0.0])

    info = getinfo(mhe3)
    @test info[:â] ≈ [-1.0] atol=5e-2

    gc_arr!(LHS, _, Âe, _, _, _, _, _, _, _, _, _) = (LHS[] = 3.5 - Âe[1])
    mhe4 = MovingHorizonEstimator(dae; He=1, nint_ym=0, gc=gc_arr!, nc=1, direct=false, hessian=false)
    updatestate!(mhe4, [0.0], [0.0], [0.0])
    info = getinfo(mhe4)
    @test info[:âarr] ≈ [3.5] atol=5e-2

    gc_a!(LHS, _, Âe, _, _, _, _, _, _, _, _, _) = (LHS[] = 1.9 - Âe[2])
    direct = false
    mhe5 = MovingHorizonEstimator(dae; He=1, nint_ym=0, gc=gc_a!, nc=1, direct=false, hessian=false)
    updatestate!(mhe5, [0.0], [0.0], [0.0])
    info = getinfo(mhe5)
    @test info[:â] ≈ [1.9] atol=5e-2

end

@testitem "MHE set model" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel([0.5], [0.3], [1.0], 0, 0, 10.0)
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    He = 5
    mhe = MovingHorizonEstimator(linmodel; He, nint_ym=0, direct=false)
    setconstraint!(mhe, x̂min=[-1000], x̂max=[1000])
    @test mhe.Â ≈ [0.5]
    @test evaloutput(mhe) ≈ [50.0]
    preparestate!(mhe, [50.0])
    x̂ = updatestate!(mhe, [2.0], [50.0])
    @test x̂ ≈ [3.0]
    newlinmodel = LinModel([0.2], [0.3], [1.0], 0, 0, 10.0)
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[3.0], fop=[3.0])
    setmodel!(mhe, newlinmodel)
    @test mhe.Â ≈ [0.2]
    @test evaloutput(mhe) ≈ [55.0]
    @test mhe.lastu0 ≈ [2.0 - 3.0]
    @test mhe.U0[1] ≈ 2.0 - 3.0
    @test mhe.Y0m[1] ≈ 50.0 - 55.0
    x̂ = preparestate!(mhe, [55.0])
    @test x̂ ≈ [3.0]
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[8.0], fop=[8.0])
    setmodel!(mhe, newlinmodel)
    @test mhe.x̂0   ≈ [3.0 - 8.0]
    @test mhe.Z̃[1] ≈ 3.0 - 8.0
    @test mhe.X̂0_old[1] ≈ 3.0 - 8.0
    @test mhe.x̂0arr_old ≈ [3.0 - 8.0]
    @test mhe.con.X̂0min ≈ repeat([-1000 - 8.0], He)
    @test mhe.con.X̂0max ≈ repeat([+1000 - 8.0], He)
    @test mhe.con.x̂0min ≈ [-1000 - 8.0]
    @test mhe.con.x̂0max ≈ [+1000 - 8.0]
    setmodel!(mhe, Q̂=[1e-3], R̂=[1e-6])
    @test mhe.cov.Q̂ ≈ [1e-3]
    @test mhe.cov.invQ̂_He ≈ diagm(repeat([1e3], He))
    @test mhe.cov.R̂ ≈ [1e-6]
    @test mhe.cov.invR̂_He ≈ diagm(repeat([1e6], He))

    linmodel = LinModel([0.5], [0.3], [1.0], 0, 0, 10.0)
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    mhe2 = MovingHorizonEstimator(
        linmodel; He, nint_ym=0, direct=false, transcription=SingleShooting()
    )
    x̂ = updatestate!(mhe2, [2.0 + 1.0], [50.0])
    @test x̂ ≈ [3.0 + 0.3] atol=1e-3
    newlinmodel = LinModel([0.5], [0.9], [1.0], 0, 0, 10.0)
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[8.0], fop=[8.0])
    setmodel!(mhe2, newlinmodel)
    initstate!(mhe2, [3.0], [55.0])
    x̂ = updatestate!(mhe2, [3.0 + 1.0], [55.0])
    @test x̂ ≈ [8.0 + 0.9] atol=1e-3

    linmodel = LinModel([0.5], [0.3], [1.0], 0, 0, 10.0)
    linmodel = setop!(linmodel, uop=[2.0], yop=[50.0], xop=[3.0], fop=[3.0])
    mhe3 = MovingHorizonEstimator(
        linmodel; He, nint_ym=0, direct=false, transcription=MultipleShooting()
    )
    x̂ = updatestate!(mhe3, [2.0 + 1.0], [50.0])
    @test x̂ ≈ [3.0 + 0.3] atol=1e-3
    newlinmodel = LinModel([0.5], [0.9], [1.0], 0, 0, 10.0)
    newlinmodel = setop!(newlinmodel, uop=[3.0], yop=[55.0], xop=[8.0], fop=[8.0])
    setmodel!(mhe3, newlinmodel)
    initstate!(mhe3, [3.0], [55.0])
    x̂ = updatestate!(mhe3, [3.0 + 1.0], [55.0])
    @test x̂ ≈ [8.0 + 0.9] atol=1e-3

    f(x,u,d,model) = model.A*x + model.Bu*u + model.Bd*d
    h(x,d,model)   = model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, 10.0, 1, 1, 1, p=linmodel, solver=nothing)
    mhe5 = MovingHorizonEstimator(nonlinmodel; He, nint_ym=0, hessian=false)
    setmodel!(mhe5, Q̂=[1e-3], R̂=[1e-6])
    @test mhe5.cov.Q̂ ≈ [1e-3]
    @test mhe5.cov.invQ̂_He ≈ diagm(repeat([1e3], He))
    @test mhe5.cov.R̂ ≈ [1e-6]
    @test mhe5.cov.invR̂_He ≈ diagm(repeat([1e6], He))
    
    @test_throws ErrorException setmodel!(mhe5, deepcopy(nonlinmodel))
    @test_throws ErrorException setmodel!(mhe, Q̂=diagm([-0.1]))
    @test_throws ErrorException setmodel!(mhe, R̂=diagm([-0.1]))

end

@testitem "MHE v.s. Kalman filters" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_d=[3]), uop=[10,50], yop=[50,30], dop=[20])
    kf  = KalmanFilter(linmodel, nint_ym=0, direct=false)
    mhe = MovingHorizonEstimator(linmodel, He=3, nint_ym=0, direct=false)
    X̂_mhe = zeros(4, 6)
    X̂_kf  = zeros(4, 6)
    for i in 1:6
        y = [50,31] + randn(2)
        x̂_mhe = preparestate!(mhe, y, [25])
        x̂_kf  = preparestate!(kf,  y, [25])
        X̂_mhe[:,i] = x̂_mhe
        X̂_kf[:,i]  = x̂_kf
        updatestate!(mhe, [11, 50], y, [25])
        updatestate!(kf,  [11, 50], y, [25])
    end
    @test X̂_mhe ≈ X̂_kf atol=1e-3 rtol=1e-3
    kf  = KalmanFilter(linmodel, nint_ym=0, direct=true)
    # recuperate P̂(-1|-1) exact value using the Kalman filter:
    preparestate!(kf, [50, 30], [20])
    σP̂ = sqrt.(diag(kf.cov.P̂))
    mhe = MovingHorizonEstimator(linmodel, He=3, nint_ym=0, direct=true, σP_0=σP̂)
    updatestate!(kf, [10, 50], [50, 30], [20])
    X̂_mhe = zeros(4, 6)
    X̂_kf  = zeros(4, 6)
    for i in 1:6
        y = [50,31] + randn(2)
        x̂_mhe = preparestate!(mhe, y, [25])
        x̂_kf  = preparestate!(kf,  y, [25])
        X̂_mhe[:,i] = x̂_mhe
        X̂_kf[:,i]  = x̂_kf
        updatestate!(mhe, [11, 50], y, [25])
        updatestate!(kf,  [11, 50], y, [25])
    end
    @test X̂_mhe ≈ X̂_kf atol=1e-3 rtol=1e-3

    f = (x,u,d,model) -> model.A*x + model.Bu*u + model.Bd*d
    h = (x,d,model)   -> model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, p=linmodel, solver=nothing)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30], dop=[20])
    ukf = UnscentedKalmanFilter(nonlinmodel, nint_ym=0, direct=false)
    ekf = ExtendedKalmanFilter(nonlinmodel, nint_ym=0, direct=false)
    mhe = MovingHorizonEstimator(nonlinmodel, He=5, nint_ym=0, direct=false, hessian=false)
    X̂_mhe = zeros(4, 6)
    X̂_ukf = zeros(4, 6)
    X̂_ekf = zeros(4, 6)
    for i in 1:6
        y = [50,31] + randn(2)
        x̂_mhe = preparestate!(mhe, y, [25])
        x̂_ukf = preparestate!(ukf,  y, [25])
        x̂_ekf = preparestate!(ekf,  y, [25])
        X̂_mhe[:,i] = x̂_mhe
        X̂_ukf[:,i] = x̂_ukf
        X̂_ekf[:,i] = x̂_ekf
        updatestate!(mhe, [11, 50], y, [25])
        updatestate!(ukf, [11, 50], y, [25])
        updatestate!(ekf, [11, 50], y, [25])
    end
    @test X̂_mhe ≈ X̂_ukf atol=1e-3 rtol=1e-3
    @test X̂_mhe ≈ X̂_ekf atol=1e-3 rtol=1e-3
    
    ukf = UnscentedKalmanFilter(nonlinmodel, nint_ym=0, direct=true)
    ekf = ExtendedKalmanFilter(nonlinmodel, nint_ym=0, direct=true)
    # recuperate P̂(-1|-1) exact value using the Unscented Kalman filter:
    preparestate!(ukf, [50, 30], [20])
    preparestate!(ekf, [50, 30], [20])
    σP̂ = sqrt.(diag(ukf.cov.P̂))
    mhe = MovingHorizonEstimator(nonlinmodel, He=5, nint_ym=0, direct=true, σP_0=σP̂, hessian=false)
    updatestate!(ukf, [10, 50], [50, 30], [20])
    updatestate!(ekf, [10, 50], [50, 30], [20])
    X̂_mhe = zeros(4, 6)
    X̂_ukf = zeros(4, 6)
    X̂_ekf = zeros(4, 6)
    for i in 1:6
        y = [50,31] + randn(2)
        x̂_mhe = preparestate!(mhe, y, [20])
        x̂_ukf = preparestate!(ukf,  y, [20])
        x̂_ekf = preparestate!(ekf,  y, [20])
        X̂_mhe[:,i] = x̂_mhe
        X̂_ukf[:,i]  = x̂_ukf
        X̂_ekf[:,i]  = x̂_ekf
        updatestate!(mhe, [11, 50], y, [20])
        updatestate!(ukf, [11, 50], y, [20])
        updatestate!(ekf, [11, 50], y, [20])
    end
    @test X̂_mhe ≈ X̂_ukf atol=1e-3 rtol=1e-3
    @test X̂_mhe ≈ X̂_ekf atol=1e-3 rtol=1e-3 
end

@testitem "MHE LinModel v.s. NonLinModel" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = setop!(LinModel(sys,Ts,i_d=[3]), uop=[10,50], yop=[50,30], dop=[20])
    f = (x,u,d,model) -> model.A*x + model.Bu*u + model.Bd*d
    h = (x,d,model)   -> model.C*x + model.Dd*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, p=linmodel, solver=nothing)
    nonlinmodel = setop!(nonlinmodel, uop=[10,50], yop=[50,30], dop=[20])
    mhe_lin = MovingHorizonEstimator(linmodel, He=5, nint_ym=0, direct=true)
    mhe_lin = setconstraint!(
        mhe_lin, x̂min=[-100, -100, -100, -100], ŵmin=[10,10,10,10]
    )
    mhe_nonlin = MovingHorizonEstimator(nonlinmodel, He=5, nint_ym=0, direct=true, hessian=false)
    mhe_nonlin = setconstraint!(
        mhe_nonlin, x̂min=[-100, -100, -100, -100], ŵmin=[10,10,10,10]
    )
    X̂_lin = zeros(4, 6)
    X̂_nonlin = zeros(4, 6)
    for i in 1:6
        y = [50,31] + randn(2)
        x̂_lin = preparestate!(mhe_lin, y, [25])
        x̂_nonlin = preparestate!(mhe_nonlin, y, [25])
        X̂_lin[:,i] = x̂_lin
        X̂_nonlin[:,i] = x̂_nonlin
        updatestate!(mhe_lin, [11, 50], y, [25])
        updatestate!(mhe_nonlin, [11, 50], y, [25])
    end
    @test X̂_lin ≈ X̂_nonlin atol=5e-3 rtol=5e-3
    mhe2_lin = MovingHorizonEstimator(linmodel, He=5, nint_ym=0, direct=false)
    mhe2_lin = setconstraint!(
        mhe2_lin, x̂min=[-100, -100, -100, -100], ŵmin=[10,10,10,10]
    )
    mhe2_nonlin = MovingHorizonEstimator(nonlinmodel, He=5, nint_ym=0, direct=false, hessian=false)
    mhe2_nonlin = setconstraint!(
        mhe2_nonlin, x̂min=[-100, -100, -100, -100], ŵmin=[10,10,10,10]
    )
    X̂_lin = zeros(4, 6)
    X̂_nonlin = zeros(4, 6)
    for i in 1:6
        y = [50,31] + randn(2)
        x̂_lin = preparestate!(mhe2_lin, y, [25])
        x̂_nonlin = preparestate!(mhe2_nonlin, y, [25])
        X̂_lin[:,i] = x̂_lin
        X̂_nonlin[:,i] = x̂_nonlin
        updatestate!(mhe2_lin, [11, 50], y, [25])
        updatestate!(mhe2_nonlin, [11, 50], y, [25])
    end
    @test X̂_lin ≈ X̂_nonlin atol=5e-3 rtol=5e-3
end

@testitem "Manual construction" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(sys,Ts,i_u=[1,2])
    f = (x,u,d,model) -> model.A*x + model.Bu*u + model.Bd*d
    h = (x,d,model)   -> model.C*x + model.Du*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 4, 2, 1, solver=nothing, p=linmodel)

    manual1 = ManualEstimator(linmodel)
    @test manual1.nym == 2
    @test manual1.nyu == 0
    @test manual1.nxs == 2
    @test manual1.nx̂ == 4
    @test manual1.nint_ym == [1, 1]

    linmodel2 = LinModel(sys,Ts,i_d=[3])
    manual2 = ManualEstimator(linmodel2, i_ym=[2])
    @test manual2.nym == 1
    @test manual2.nyu == 1
    @test manual2.nxs == 1
    @test manual2.nx̂ == 5
    @test manual2.nint_ym == [1]

    manual3 = ManualEstimator(linmodel, nint_ym=0)
    @test manual3.nxs == 0
    @test manual3.nx̂ == 2
    @test manual3.nint_ym == [0, 0]

    manual4 = ManualEstimator(linmodel, nint_ym=[2,2])
    @test manual4.nxs == 4
    @test manual4.nx̂ == 6

    manual5 = ManualEstimator(linmodel, nint_u=[1,1])
    @test manual5.nxs == 2
    @test manual5.nx̂  == 4
    @test manual5.nint_u  == [1, 1]
    @test manual5.nint_ym == [0, 0]

    linmodel2 = LinModel{Float32}(0.5*ones(1,1), ones(1,1), ones(1,1), zeros(1,0), zeros(1,0), 1.0)
    manual6 = ManualEstimator(linmodel2)
    @test isa(manual6, ManualEstimator{Float32})

    manual7 = ManualEstimator(nonlinmodel)
    @test manual7.nym == 2
    @test manual7.nyu == 0
    @test manual7.nxs == 2
    @test manual7.nx̂ == 6
end

@testitem "Manual estimator methods" setup=[SetupMPCtests] begin
    using .SetupMPCtests, ControlSystemsBase, LinearAlgebra
    linmodel = LinModel(sys,Ts,i_u=[1,2])
    f = (x,u,d,model) -> model.A*x + model.Bu*u + model.Bd*d
    h = (x,d,model)   -> model.C*x + model.Du*d
    nonlinmodel = NonLinModel(f, h, Ts, 2, 2, 2, 0, solver=nothing, p=linmodel)

    manual1 = ManualEstimator(linmodel)
    u, y, d = [11, 52], [50, 30], Float64[]
    preparestate!(manual1, y, d)
    @test manual1.x̂0 ≈ zeros(4)
    updatestate!(manual1, u, y, d)
    @test manual1.x̂0 ≈ zeros(4)
    setstate!(manual1, [1, 2, 3, 4])
    @test manual1.x̂0 ≈ [1, 2, 3, 4]

    manual2 = ManualEstimator(nonlinmodel)
    u, y, d = [11, 52], [50, 30], Float64[]
    preparestate!(manual2, y, d)
    @test manual2.x̂0 ≈ zeros(4)
    updatestate!(manual2, u, y, d)
    @test manual2.x̂0 ≈ zeros(4)
    setstate!(manual2, [1, 2, 3, 4])
    @test manual2.x̂0 ≈ [1, 2, 3, 4]
end