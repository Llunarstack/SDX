# Optional research schedule. Prints IDDPM cosine betas, one per line.
# python -m scripts.tools julia_schedule compares this with diffusion.schedules.

function cosine_betas(n::Int; max_beta::Float64=0.999)
    s = 0.008
    f(t) = cos((t + s) / (1 + s) * pi / 2)^2
    abar0 = f(0.0)
    betas = Float64[]
    prev = 1.0
    for i in 1:n
        t = i / n
        abar = f(t) / abar0
        beta = min(max_beta, 1 - abar / prev)
        push!(betas, beta)
        prev = abar
    end
    return betas
end

n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1000
for b in cosine_betas(n)
    println(b)
end
