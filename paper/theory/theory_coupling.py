"""Symbolic derivation of the wide-angle coupling residual.

Establishes the narrow-angle operator as linear and factorizing, the Taylor
series of the exact square root and the strict Pade operators, the second-order
term as the source of the q_y q_z cross term, and the leading single-step
non-separable phase.
"""
import sympy as sp

q, qy, qz = sp.symbols("q q_y q_z")

R_narrow = 1 - q / 2
R_exact = sp.sqrt(1 - q)
R_p22 = (16 - 20 * q + 5 * q ** 2) / (16 - 12 * q + q ** 2)
R_p21 = (8 - 8 * q + q ** 2) / (4 * (2 - q))


def series(expr, n=6):
    return sp.series(expr, q, 0, n).removeO()


print("=== Taylor expansions in q ===")
for name, expr in [("narrow", R_narrow), ("exact sqrt", R_exact),
                   ("pade22", R_p22), ("pade21", R_p21)]:
    print("%-10s %s" % (name, sp.expand(series(expr))))

print("\n=== order of agreement with exact sqrt ===")
for name, expr in [("pade22", R_p22), ("pade21", R_p21)]:
    diff = sp.series(expr - R_exact, q, 0, 7)
    print("%-7s R - sqrt(1-q) = %s" % (name, diff))

print("\n=== coefficient of q^2 (cross-term source) ===")
for name, expr in [("exact", R_exact), ("pade22", R_p22),
                   ("pade21", R_p21)]:
    c2 = sp.series(expr, q, 0, 3).removeO().coeff(q, 2)
    print("%-7s c2 = %s" % (name, sp.nsimplify(c2)))

print("\n=== mixed term after q = q_y + q_z, through O(2) ===")
for name, expr in [("exact", R_exact), ("pade22", R_p22),
                   ("pade21", R_p21)]:
    expanded = sp.expand(series(expr, 3).subs(q, qy + qz))
    cross = expanded.coeff(qy * qz)
    print("%-7s expansion=%s ; q_y q_z coefficient = %s"
          % (name, expanded, cross))

print("\n=== single-step wide-angle correction dR = R - (1 - q/2) ===")
for name, expr in [("exact", R_exact), ("pade22", R_p22),
                   ("pade21", R_p21)]:
    dR = sp.series(expr - R_narrow, q, 0, 4).removeO()
    dR_mixed = sp.expand(dR.subs(q, qy + qz)).coeff(qy * qz)
    print("%-7s dR=%s ; mixed coeff = %s"
          % (name, sp.expand(dR), dR_mixed))
