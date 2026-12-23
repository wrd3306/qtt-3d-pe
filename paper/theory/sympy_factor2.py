"""Symbolic L2 geometry of the Gaussian and the coupling profile h.

Computes the inner products of g and h over the real line and isolates the
component of h orthogonal to g, which sets the second singular direction.
"""
import sympy as sp

y, sigma_y = sp.symbols("y sigma_y", positive=True)
g = sp.exp(-y ** 2 / (2 * sigma_y ** 2))
h = (1 / sigma_y ** 2 - y ** 2 / sigma_y ** 4) * g


def inner(f1, f2):
    return sp.integrate(f1 * f2, (y, -sp.oo, sp.oo))


gg = sp.simplify(inner(g, g))
gh = sp.simplify(inner(g, h))
hh = sp.simplify(inner(h, h))
print("||g||^2 =", gg)
print("<g,h>  =", gh, " -> projection coefficient <g,h>/||g||^2 =",
      sp.simplify(gh / gg))
print("||h||^2 =", hh)

c = sp.simplify(gh / gg)
hperp_sq = sp.simplify(hh - c ** 2 * gg)
print("||h_perp||^2 =", hperp_sq)
print("||h_perp||   =", sp.simplify(sp.sqrt(hperp_sq)))
