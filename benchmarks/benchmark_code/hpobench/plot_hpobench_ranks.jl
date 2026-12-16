using CairoMakie
using JLD2

const STYLES = Dict("random" => ("Random", 1), "hyperband" => ("Hyperband", 3), "asha" => ("ASHA", 2),
                    "bohb" => ("BOHB", 4), "dehb" => ("DEHB", 5), "gp" => ("GP", 6))
const SUMMARY = joinpath(@__DIR__, "..", "..", "results", "hpobench_processed", "summary.jld2")
const OUTDIR = joinpath(@__DIR__, "..", "..", "..", "docs", "src", "figures")

samplers, problems, repeats, grid, ranks, lower, upper, regrets, regret_lower, regret_upper =
    JLD2.load(SUMMARY, "samplers", "problems", "repeats", "grid", "ranks", "lower", "upper", "regrets", "regret_lower",
              "regret_upper")

fig = Figure(size=(1600, 750), fontsize=22)
title = "HPOBench tabular, $(length(problems)) problem$(length(problems) == 1 ? "" : "s") ($repeats repeat$(repeats == 1 ? "" : "s"))"
Label(fig[0, 1:2], title; font=:bold, fontsize=30)
ax = Axis(fig[1, 1]; xlabel="fraction of the time limit", ylabel="mean rank", xscale=log10, xlabelsize=28,
          ylabelsize=28)
regret_ax = Axis(fig[1, 2]; xlabel="fraction of the time limit", ylabel="mean normalized regret", xscale=log10,
                 yscale=log10, xlabelsize=28, ylabelsize=28)
for (k, sampler) in enumerate(samplers)
    label, color = STYLES[sampler]
    band!(ax, grid, lower[k, :], upper[k, :]; color=(Makie.wong_colors()[color], 0.25))
    stairs!(ax, grid, ranks[k, :]; step=:post, label=label, color=Makie.wong_colors()[color], linewidth=2)
    band!(regret_ax, grid, regret_lower[k, :], regret_upper[k, :]; color=(Makie.wong_colors()[color], 0.25))
    stairs!(regret_ax, grid, regrets[k, :]; step=:post, color=Makie.wong_colors()[color], linewidth=2)
end
xlims!(ax, first(grid), 1)
xlims!(regret_ax, 1e-4, 1)
ylims!(ax, 0.9, length(samplers) + 0.1)
Legend(fig[1, 3], ax; framevisible=false)
mkpath(OUTDIR)
path = joinpath(OUTDIR, "hpobench_ranks.png")
save(path, fig)
println("plot written to $path")
