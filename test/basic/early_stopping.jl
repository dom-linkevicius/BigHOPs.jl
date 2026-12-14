const EARLY_STOPPING_CALLS = Ref(0)
creeping(_) = (EARLY_STOPPING_CALLS[] += 1; 1.0 - 1e-3 * EARLY_STOPPING_CALLS[])
nan_after_first_call(_) = (EARLY_STOPPING_CALLS[] += 1; EARLY_STOPPING_CALLS[] == 1 ? 1.0 : NaN)

@testset "Early stopping" begin
    @info "Testing early stopping"

    space = (a=Continuous(0.0, 1.0),)

    ho_flat = Hyperoptimizer(_ -> 1.0, space; n=100)
    run!(ho_flat; patience=5, show_progress=false)
    @test length(ho_flat.runs) == 6
    @test ho_flat.status == BigHOPs.Finished
    run!(ho_flat; patience=5, show_progress=false)
    @test length(ho_flat.runs) == 11

    ho_default = Hyperoptimizer(_ -> 1.0, space; n=20)
    run!(ho_default; show_progress=false)
    @test length(ho_default.runs) == 20

    for (tolerances, patience, n_runs) in (((abstol=1e-2,), 5, 6), ((abstol=1e-4,), 5, 50),
                                           ((reltol=1e-2,), 5, 6), ((reltol=1e-4,), 5, 50),
                                           ((abstol=1e-2,), 20, 50))
        EARLY_STOPPING_CALLS[] = 0
        ho = Hyperoptimizer(creeping, space; n=50)
        run!(ho; patience=patience, tolerances..., show_progress=false)
        @test length(ho.runs) == n_runs
    end

    EARLY_STOPPING_CALLS[] = 0
    ho_failing = Hyperoptimizer(nan_after_first_call, space; n=10)
    @test_logs (:warn, r"NaN") match_mode=:any run!(ho_failing; patience=3, show_progress=false)
    @test length(ho_failing.runs) == 10

    @test_throws ArgumentError run!(ho_default; patience=0)
    @test_throws ArgumentError run!(ho_default; abstol=-1)
    @test_throws ArgumentError run!(ho_default; reltol=-1)
end
