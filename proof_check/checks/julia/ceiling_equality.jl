# Part 15, Step 5(d) [C15.10]: the equality set of the six-point ceiling has at most 30 points on the chart (z1,z2,z3) = (0,1,inf).
#   julia --project=checks/julia checks/julia/ceiling_equality.jl QQ   (rigorous, exact rationals; about 30 minutes)
#   julia --project=checks/julia checks/julia/ceiling_equality.jl      (same chain modulo p = 2^31-1; about 2 minutes)
# Only exact identities are trusted: G0 = M0*F, Delta_z*g = sum q*G0, Delta_w*g = sum q*G1 (each verified by expansion here), and the
# count of monomials not divisible by any leading monomial of G2, which bounds dim C[x]/<G2> for ANY finite set G2.
using Groebner, AbstractAlgebra
import JSON
DATA = joinpath(@__DIR__, "..", "data")
C = JSON.parsefile(joinpath(DATA, "ceiling_certificate.json")); B = JSON.parsefile(joinpath(DATA, "ceiling_equality_basis.json"))
field = (length(ARGS) > 0 && ARGS[1] == "QQ") ? QQ : GF(2147483647)
R, (t,Z3,W3,z4,z5,z6,w4,w5,w6) = polynomial_ring(field, ["t","Z3","W3","z4","z5","z6","w4","w5","w6"], internal_ordering=:degrevlex)
VARS = [t,Z3,W3,z4,z5,z6,w4,w5,w6]
z = [R(0),R(1),Z3,z4,z5,z6]; w = [R(0),R(1),W3,w4,w5,w6]
E = [(e[1]+1,e[2]+1) for e in C["EDGES"]]
dp = [(z[i]-z[j])*(w[i]-w[j]) for (i,j) in E]
mono(mg) = prod(dp[k]^mg[k] for k in 1:15)
GE = [mono(mg) for mg in C["EVEN"]]
@assert all(degree(g,Z3)==2 && degree(g,W3)==2 for g in GE)        # uniform weight: bidegree (2,2) in the third puncture
lead(f) = coeff(f, [Z3,W3], [2,2])                                  # value at z3 = w3 = infinity in homogeneous coordinates
F = [lead(sum(field(BigInt(c[k]))*GE[k] for k in eachindex(c) if c[k] != 0)) for c in B["basis"]]
@assert length(F) == 95 && all(!iszero, F)
pairs = [(i,j) for i in [1,2,4,5,6] for j in [4,5,6] if j > i]
Dz = prod(z[i]-z[j] for (i,j) in pairs); Dw = prod(w[i]-w[j] for (i,j) in pairs)
DRL = DegRevLex(VARS...); blk = DegRevLex([t]) * DegRevLex(VARS[2:end])
G0, M0 = groebner_with_change_matrix(F; ordering=DRL)
ok0 = all(sum((M0[i,j]*F[j] for j in eachindex(F) if !iszero(M0[i,j])); init=R(0)) == G0[i] for i in eachindex(G0))
println("C15.10 step 0: |G0| = ", length(G0), "; identity G0 = M0*F exact: ", ok0)
function satstep(Gprev, Dfac, label)
    Gs = groebner(filter(g -> degree(g,t) == 0, groebner(vcat(Gprev, [1 - t*Dfac]); ordering=blk)); ordering=DRL)
    ok = true; ex = Int[]
    for g in Gs
        p = g; found = false
        for e in 0:6
            q, r = divrem(p, Gprev)
            if iszero(r) && sum(q[i]*Gprev[i] for i in eachindex(Gprev)) == p
                push!(ex, e); found = true; break
            end
            p *= Dfac
        end
        ok &= found
    end
    println("C15.10 ", label, ": |G| = ", length(Gs), "; identity Delta^e g = sum q*Gprev exact for all g: ", ok, "; exponents ", sort(unique(ex)))
    Gs
end
G1 = satstep(G0, Dz, "step 1 (Delta_z)")
G2 = satstep(G1, Dw, "step 2 (Delta_w)")
LM = [exponent_vector(leading_monomial(g), 1) for g in G2]
@assert all(e[1:3] == [0,0,0] for e in LM)
LM = [e[4:9] for e in LM]
pure = [[i for (i,e) in enumerate(LM) if sum(e) == e[v] && e[v] > 0] for v in 1:6]
@assert all(!isempty, pure)
bounds = [minimum(LM[i][v] for i in pure[v]) for v in 1:6]; cnt = 0
for e in Iterators.product((0:b-1 for b in bounds)...)
    any(all(e[v] >= l[v] for v in 1:6) for l in LM) || (global cnt += 1)
end
println("C15.10 field ", field, ": standard monomials = ", cnt)
