using CairoMakie
using JLD2
using Statistics: mean, median, quantile, std

const RESULTS_DIR = joinpath(@__DIR__, "..", "..", "results", "hyperband_comparison")
const OUTDIR = joinpath(@__DIR__, "..", "..", "..", "docs", "src", "figures")
const IMPLEMENTATIONS = (("hyperband", "Our Hyperband", Makie.wong_colors()[3]), ("asha", "Our ASHA", Makie.wong_colors()[2]),
                         ("hpbandster", "automl/HpBandSter 0.7.4", Makie.wong_colors()[5]))
const XLIMS = (0, 63)
const YLIMS = (0.18, 0.32)
const GRID = range(0, 63; length=1261)

function incumbent_test_error(trials)
    curve = Vector{Float64}(undef, length(trials.r))
    best_val_error, best_test_error = Inf, NaN
    for i in eachindex(trials.r)
        if trials.val_error[i] < best_val_error
            best_val_error, best_test_error = trials.val_error[i], trials.test_error[i]
        end
        curve[i] = best_test_error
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
    paths = filter(endswith(".jld2"), readdir(joinpath(RESULTS_DIR, "cifar10_$impl"); join=true))
    rows = map(paths) do path
        trials, r_max = JLD2.load(path, "trials", "r_max")
        on_grid(cumsum(Float64.(trials.r)) ./ r_max, incumbent_test_error(trials))
    end
    return permutedims(reduce(hcat, rows))
end

columnwise(f, curves) = [any(isnan, c) ? NaN : f(c) for c in eachcol(curves)]

standard_error(c) = std(c) / sqrt(length(c))

fig = Figure(size=(1500, 600), fontsize=24, figure_padding=(4, 24, 4, 4))
axes = [Axis(fig[3, col]; title=title, xlabel="multiple of R used", ylabel="test error")
        for (col, title) in enumerate(("mean and standard error", "median and interquartile range"))]
repeats = Int[]
for (impl, label, color) in IMPLEMENTATIONS
    curves = load_curves(impl)
    push!(repeats, size(curves, 1))
    lines!(axes[1], GRID, columnwise(mean, curves); label=label, color=color)
    band!(axes[1], GRID, columnwise(c -> mean(c) - standard_error(c), curves), columnwise(c -> mean(c) + standard_error(c), curves); color=(color, 0.15))
    lines!(axes[2], GRID, columnwise(median, curves); color=color)
    band!(axes[2], GRID, columnwise(c -> quantile(c, 0.25), curves), columnwise(c -> quantile(c, 0.75), curves); color=(color, 0.15))
end
for ax in axes
    xlims!(ax, XLIMS...)
    ylims!(ax, YLIMS...)
end
Legend(fig[2, 1:2], axes[1]; orientation=:horizontal, framevisible=false, tellwidth=false)
Label(fig[1, 1:2], "CIFAR-10, cuda-convnet ($(minimum(repeats)) repeats)"; font=:bold, fontsize=24, tellwidth=false)
mkpath(OUTDIR)
path = joinpath(OUTDIR, "cifar10_hyperband_comparison.png")
save(path, fig)
println("plot written to $path")
