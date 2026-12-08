using CairoMakie
using JLD2
using Statistics: mean, median, quantile, std

const RESULTS_DIR = joinpath(@__DIR__, "..", "..", "results", "bohb_comparison")
const OUTDIR = joinpath(@__DIR__, "..", "..", "..", "docs", "src", "figures")
const NCAT = 8
const NCONT = 8
const IMPLEMENTATIONS = (("ours", "Our BOHB", Makie.wong_colors()[4]), ("automl", "automl/HpBandSter 0.7.4", Makie.wong_colors()[5]))
const XLIMS = (1e-1, 1e4)
const YLIMS = (1e-5, 1e0)
const GRID = exp10.(range(-2, 6; length=160))

function validation_regret(trials, d)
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
        on_grid(cumsum(Float64.(trials.r)) ./ r_max, validation_regret(trials, NCAT + NCONT))
    end
    return permutedims(reduce(hcat, rows))
end

columnwise(f, curves, bottom) = [any(isnan, c) ? NaN : max(f(c), bottom) for c in eachcol(curves)]

standard_error(c) = std(c) / sqrt(length(c))

decades = floor(Int, log10(YLIMS[1])):ceil(Int, log10(YLIMS[2]))
bottom = YLIMS[1] / 10
fig = Figure(size=(1500, 600), fontsize=24, figure_padding=(4, 24, 4, 4))
axes = [Axis(fig[3, col]; title=title, xlabel="cumulative budget / b_max", ylabel="validation regret", xscale=log10, yscale=log10,
             xticks=Makie.LogTicks(-2:6), xminorticksvisible=true, xminorgridvisible=true,
             xminorticks=[d * 10.0^e for e in -2:5 for d in 2:9],
             yticks=Makie.LogTicks(decades), yminorticksvisible=true, yminorgridvisible=true,
             yminorticks=[m * 10.0^e for e in decades for m in 2:9])
        for (col, title) in enumerate(("mean and standard error", "median and interquartile range"))]
repeats = Int[]
for (impl, label, color) in IMPLEMENTATIONS
    curves = load_curves(impl)
    push!(repeats, size(curves, 1))
    lines!(axes[1], GRID, columnwise(mean, curves, bottom); label=label, color=color)
    band!(axes[1], GRID, columnwise(c -> mean(c) - standard_error(c), curves, bottom), columnwise(c -> mean(c) + standard_error(c), curves, bottom); color=(color, 0.15))
    lines!(axes[2], GRID, columnwise(median, curves, bottom); color=color)
    band!(axes[2], GRID, columnwise(c -> quantile(c, 0.25), curves, bottom), columnwise(c -> quantile(c, 0.75), curves, bottom); color=(color, 0.15))
end
for ax in axes
    xlims!(ax, XLIMS...)
    ylims!(ax, YLIMS...)
end
Legend(fig[2, 1:2], axes[1]; orientation=:horizontal, framevisible=false, tellwidth=false)
Label(fig[1, 1:2], "Stochastic Counting Ones, $NCAT categorical + $NCONT continuous ($(minimum(repeats)) repeats)"; font=:bold, fontsize=24, tellwidth=false)
mkpath(OUTDIR)
path = joinpath(OUTDIR, "counting_ones_$(NCAT + NCONT)d_bohb_comparison.png")
save(path, fig)
println("plot written to $path")
