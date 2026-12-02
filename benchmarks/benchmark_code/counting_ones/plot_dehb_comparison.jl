using CairoMakie
using JLD2
using Statistics: mean, std

const RESULTS_DIR = joinpath(@__DIR__, "..", "..", "results", "dehb_comparison")
const OUTDIR = joinpath(@__DIR__, "..", "..", "..", "docs", "src", "figures")
const NCAT = 32
const NCONT = 32
const IMPLEMENTATIONS = (("ours", "Our DEHB", Makie.wong_colors()[2]), ("automl", "automl/DEHB 0.1.2", Makie.wong_colors()[5]))
const XLIMS = (0.015, 1e6)
const YLIMS = (0.015, 0.5)
const GRID = exp10.(range(-2, 6; length=160))

function hpbandster_measured_regret(trials, d)
    curve = Vector{Float64}(undef, length(trials.r))
    incumbent_value, incumbent_r = Inf, 0
    for i in eachindex(trials.r)
        r = Int(trials.r[i])
        if r >= incumbent_r && trials.value[i] < incumbent_value
            incumbent_value, incumbent_r = trials.value[i], r
        end
        curve[i] = (incumbent_value + d) / d
    end
    return curve
end

function on_grid(budget, curve)
    out, j = fill(NaN, length(GRID)), 0
    for (i, g) in enumerate(GRID)
        while j < length(budget) && budget[j+1] <= g
            j += 1
        end
        if j > 0 && g <= budget[end]
            out[i] = curve[j]
        end
    end
    return out
end

function load_curves(impl)
    paths = filter(endswith(".jld2"), readdir(joinpath(RESULTS_DIR, "counting_ones_$(NCAT)cat_$(NCONT)cont_$impl"); join=true))
    rows = map(paths) do path
        trials, r_max = JLD2.load(path, "trials", "r_max")
        on_grid(cumsum(Float64.(trials.r)) ./ r_max, hpbandster_measured_regret(trials, NCAT + NCONT))
    end
    return permutedims(reduce(hcat, rows))
end

columnwise(f, curves, bottom) = [any(isnan, c) ? NaN : max(f(c), bottom) for c in eachcol(curves)]

standard_error(c) = std(c) / sqrt(length(c))

decades = floor(Int, log10(YLIMS[1])):ceil(Int, log10(YLIMS[2]))
bottom = YLIMS[1] / 10
fig = Figure(size=(850, 550), fontsize=24, figure_padding=(4, 24, 4, 4))
ax = Axis(fig[3, 1]; xlabel="cumulative budget / b_max", ylabel="validation regret", xscale=log10, yscale=log10,
          xticks=Makie.LogTicks(-2:6), xminorticksvisible=true, xminorgridvisible=true,
          xminorticks=[d * 10.0^e for e in -2:5 for d in 2:9],
          yticks=Makie.LogTicks(decades), yminorticksvisible=true, yminorgridvisible=true,
          yminorticks=[m * 10.0^e for e in decades for m in 2:9])
repeats = Int[]
for (impl, label, color) in IMPLEMENTATIONS
    curves = load_curves(impl)
    push!(repeats, size(curves, 1))
    lines!(ax, GRID, columnwise(mean, curves, bottom); label=label, color=color)
    band!(ax, GRID, columnwise(c -> mean(c) - standard_error(c), curves, bottom), columnwise(c -> mean(c) + standard_error(c), curves, bottom); color=(color, 0.15))
end
ax.title = "$(minimum(repeats)) repeats"
xlims!(ax, XLIMS...)
ylims!(ax, YLIMS...)
Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=false, tellwidth=false)
Label(fig[1, 1], "Stochastic Counting Ones, $NCAT categorical + $NCONT continuous"; font=:bold, fontsize=24, tellwidth=false)
mkpath(OUTDIR)
path = joinpath(OUTDIR, "counting_ones_$(NCAT + NCONT)d_dehb_comparison.png")
save(path, fig)
println("plot written to $path")
