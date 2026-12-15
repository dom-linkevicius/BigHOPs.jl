using JLD2
using StableRNGs

const SAMPLERS = ("random", "hyperband", "asha", "bohb", "dehb", "gp")
const RESULTS_DIR = joinpath(@__DIR__, "..", "..", "results", "hpobench")
const PROCESSED_DIR = joinpath(@__DIR__, "..", "..", "results", "hpobench_processed")
const GRID = exp10.(range(-5, 0; length=200))
const DRAWS = 5000
const BOOTSTRAPS = 1000
const EXTREMES = Dict(String(name) => (parse(Float64, lo), parse(Float64, hi))
                      for (name, lo, hi, _) in split.(readlines(joinpath(@__DIR__, "table_extremes.csv"))[2:end], ","))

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

sampler_problems(sampler) = filter(p -> isdir(joinpath(RESULTS_DIR, p, sampler)) && !isempty(result_paths(p, sampler)),
                                   readdir(RESULTS_DIR))

curves_path(sampler) = joinpath(PROCESSED_DIR, "curves", "$sampler.jld2")

function stale(sampler)
    path = curves_path(sampler)
    isfile(path) && JLD2.load(path, "grid") == GRID || return true
    newest = maximum(mtime(f) for p in sampler_problems(sampler) for f in result_paths(p, sampler); init=0.0)
    return newest > mtime(path)
end

function sampler_curves(sampler)
    stale(sampler) || return JLD2.load(curves_path(sampler), "curves")
    problems = sampler_problems(sampler)
    isempty(problems) && error("no results for $sampler in $RESULTS_DIR")
    loaded = Vector{Vector{Vector{Float64}}}(undef, length(problems))
    Threads.@threads for i in eachindex(problems)
        loaded[i] = load_curves(problems[i], sampler)
    end
    curves = Dict(zip(problems, loaded))
    mkpath(dirname(curves_path(sampler)))
    JLD2.jldsave(curves_path(sampler); grid=GRID, curves)
    println("processed $sampler")
    return curves
end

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

function resample_weights(rng, n)
    weights = zeros(Int, n)
    for a in rand(rng, 1:n, n)
        weights[a] += 1
    end
    return weights
end

function weighted_below!(acc, runs_k, weights_k, runs_j, weights_j)
    fill!(acc, 0.0)
    for (x, u) in zip(runs_k, weights_k), (y, v) in zip(runs_j, weights_j)
        u * v == 0 && continue
        @. acc += u * v * ((y < x) + (y == x) / 2)
    end
    acc ./= sum(weights_k) * sum(weights_j)
    return acc
end

function bootstrap_ranks(all_curves, seed)
    rng = StableRNG(seed)
    totals = zeros(length(first(all_curves)), length(GRID))
    acc = zeros(length(GRID))
    for p in rand(rng, eachindex(all_curves), length(all_curves))
        curves = all_curves[p]
        weights = [resample_weights(rng, length(c)) for c in curves]
        for k in eachindex(curves), j in k+1:length(curves)
            weighted_below!(acc, curves[k], weights[k], curves[j], weights[j])
            totals[k, :] .+= acc
            totals[j, :] .+= 1 .- acc
        end
    end
    return 1 .+ totals ./ length(all_curves)
end

function bootstrap_regrets(all_regrets, seed)
    rng = StableRNG(seed)
    totals = zeros(length(first(all_regrets)), length(GRID))
    acc = zeros(length(GRID))
    for p in rand(rng, eachindex(all_regrets), length(all_regrets))
        regrets = all_regrets[p]
        weights = [resample_weights(rng, length(c)) for c in regrets]
        for k in eachindex(regrets)
            fill!(acc, 0.0)
            for (c, w) in zip(regrets[k], weights[k])
                w == 0 && continue
                acc .+= w .* c
            end
            totals[k, :] .+= acc ./ sum(weights[k])
        end
    end
    return totals ./ length(all_regrets)
end

samplers = isempty(ARGS) ? collect(SAMPLERS) : ARGS
per_sampler = [sampler_curves(sampler) for sampler in samplers]
problems = sort(collect(intersect(keys.(per_sampler)...)))
skipped = sort(collect(setdiff(union(keys.(per_sampler)...), problems)))
isempty(skipped) || println("skipping problems without results for every sampler: ", join(skipped, ", "))
rng = StableRNG(1)
totals = zeros(length(samplers), length(GRID))
repeats = typemax(Int)
all_curves = Vector{Vector{Vector{Float64}}}[]
all_regrets = Vector{Vector{Vector{Float64}}}[]
for problem in problems
    curves = [c[problem] for c in per_sampler]
    global repeats = min(repeats, minimum(length, curves))
    add_ranks!(totals, curves, rng)
    push!(all_curves, curves)
    lo, hi = EXTREMES[problem]
    push!(all_regrets, [[replace((c .- lo) ./ (hi - lo), Inf => 1.0) for c in runs] for runs in curves])
end
ranks = totals ./ (DRAWS * length(problems))
regrets = zeros(length(samplers), length(GRID))
for per_problem in all_regrets, (k, runs) in enumerate(per_problem)
    regrets[k, :] .+= sum(runs) ./ (length(runs) * length(all_regrets))
end
samples = Vector{Matrix{Float64}}(undef, BOOTSTRAPS)
regret_samples = Vector{Matrix{Float64}}(undef, BOOTSTRAPS)
Threads.@threads for b in 1:BOOTSTRAPS
    samples[b] = bootstrap_ranks(all_curves, b)
    regret_samples[b] = bootstrap_regrets(all_regrets, b)
end
sorted = sort.(eachslice(stack(samples); dims=(1, 2)))
lower = getindex.(sorted, round(Int, 0.025 * BOOTSTRAPS))
upper = getindex.(sorted, round(Int, 0.975 * BOOTSTRAPS))
regret_sorted = sort.(eachslice(stack(regret_samples); dims=(1, 2)))
regret_lower = getindex.(regret_sorted, round(Int, 0.025 * BOOTSTRAPS))
regret_upper = getindex.(regret_sorted, round(Int, 0.975 * BOOTSTRAPS))

path = joinpath(PROCESSED_DIR, "summary.jld2")
JLD2.jldsave(path; samplers, problems, repeats, grid=GRID, ranks, lower, upper, regrets, regret_lower, regret_upper)
println("summary written to $path")
