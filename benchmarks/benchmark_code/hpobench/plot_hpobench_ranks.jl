using CairoMakie
using JLD2
using StableRNGs

const SAMPLERS = (("random", "Random", 1), ("hyperband", "Hyperband", 3), ("asha", "ASHA", 2), ("bohb", "BOHB", 4),
                  ("dehb", "DEHB", 5), ("gp", "GP", 6))
const RESULTS_DIR = joinpath(@__DIR__, "..", "..", "results", "hpobench")
const OUTDIR = joinpath(@__DIR__, "..", "..", "..", "docs", "src", "figures")
const GRID = exp10.(range(-5, 0; length=200))
const DRAWS = 5000

function incumbent_trajectory(trials)
    times, values = Float64[], Float64[]
    best_r, best_value = 0, Inf
    for i in sortperm(trials.finish)
        r, value = Int(trials.r[i]), trials.val_error[i]
        if r > best_r || (r == best_r && value < best_value)
            best_r, best_value = r, value
            push!(times, trials.finish[i])
            push!(values, value)
        end
    end
    return times, values
end

function on_grid(times, values)
    out, j = fill(Inf, length(GRID)), 0
    for (i, t) in enumerate(GRID)
        while j < length(times) && times[j+1] <= t
            j += 1
        end
        if j > 0
            out[i] = values[j]
        end
    end
    return out
end

result_paths(problem, sampler) = filter(endswith(".jld2"), readdir(joinpath(RESULTS_DIR, problem, sampler); join=true))

function load_curve(path)
    trials, time_limit = JLD2.load(path, "trials", "time_limit")
    times, values = incumbent_trajectory(trials)
    return on_grid(times ./ time_limit, values)
end

load_curves(problem, sampler) = [load_curve(path) for path in result_paths(problem, sampler)]

complete(problem) = all(isdir(joinpath(RESULTS_DIR, problem, s)) && !isempty(result_paths(problem, s)) for (s, _, _) in SAMPLERS)

rank_of(column, x) = 1 + count(<(x), column) + (count(==(x), column) - 1) / 2

function add_ranks!(totals, curves, rng)
    for _ in 1:DRAWS
        picked = [rand(rng, c) for c in curves]
        for i in eachindex(GRID)
            column = [p[i] for p in picked]
            totals[:, i] .+= rank_of.(Ref(column), column)
        end
    end
    return totals
end

problems = filter(p -> isdir(joinpath(RESULTS_DIR, p)), readdir(RESULTS_DIR))
skipped = filter(!complete, problems)
isempty(skipped) || println("skipping problems without results for every sampler: ", join(skipped, ", "))
problems = filter(complete, problems)
rng = StableRNG(1)
totals = zeros(length(SAMPLERS), length(GRID))
repeats = typemax(Int)
for problem in problems
    curves = [load_curves(problem, sampler) for (sampler, _, _) in SAMPLERS]
    global repeats = min(repeats, minimum(length, curves))
    add_ranks!(totals, curves, rng)
end
ranks = totals ./ (DRAWS * length(problems))

fig = Figure(size=(1000, 550), fontsize=22)
title = "HPOBench tabular, $(length(problems)) problem$(length(problems) == 1 ? "" : "s") ($repeats repeat$(repeats == 1 ? "" : "s"))"
ax = Axis(fig[1, 1]; title=title, xlabel="fraction of the time limit", ylabel="mean rank", xscale=log10)
for (k, (_, label, color)) in enumerate(SAMPLERS)
    stairs!(ax, GRID, ranks[k, :]; step=:post, label=label, color=Makie.wong_colors()[color], linewidth=2)
end
xlims!(ax, first(GRID), 1)
ylims!(ax, 0.9, length(SAMPLERS) + 0.1)
Legend(fig[1, 2], ax; framevisible=false)
mkpath(OUTDIR)
path = joinpath(OUTDIR, "hpobench_ranks.png")
save(path, fig)
println("plot written to $path")
