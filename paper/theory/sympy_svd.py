"""Symbolic singular values of the two-basis coupling coefficient matrix.

Builds the coefficient matrix in the normalized basis {g, h_perp} and takes its
exact singular values. Because the small singular value contains nested square
roots, its weak-coupling coefficient is recovered with a limit rather than a
plain series, giving the leading s2/s1 and its factor relative to the moment.
"""
import sympy as sp

alpha, sigma_y, sigma_z = sp.symbols(
    "alpha sigma_y sigma_z", positive=True)

Gy = sp.pi ** sp.Rational(1, 4) * sp.sqrt(sigma_y)
Gz = sp.pi ** sp.Rational(1, 4) * sp.sqrt(sigma_z)
Py = sp.sqrt(2) * sp.pi ** sp.Rational(1, 4) / (
    2 * sigma_y ** sp.Rational(3, 2))
Pz = sp.sqrt(2) * sp.pi ** sp.Rational(1, 4) / (
    2 * sigma_z ** sp.Rational(3, 2))
cy, cz = 1 / (2 * sigma_y ** 2), 1 / (2 * sigma_z ** 2)

matrix = sp.Matrix([
    [(1 + alpha * cy * cz) * Gy * Gz, alpha * cy * Gy * Pz],
    [alpha * cz * Py * Gz, alpha * Py * Pz],
])
singular = matrix.singular_values()
s1, s2 = singular[0], singular[1]
ratio = s2 / s1

# Leading weak-coupling coefficient: s2/s1 = alpha * c, with c found by a limit.
leading_c = sp.simplify(sp.limit(ratio / alpha, alpha, 0))
# The moment formula X/(16 sy^2 sz^2 k0^3) is alpha/(4 sy^2 sz^2) in alpha.
moment_c = 1 / (4 * sigma_y ** 2 * sigma_z ** 2)
print("exact singular values:")
print("  s1 =", sp.simplify(s1))
print("  s2 =", sp.simplify(s2))
print("leading s2/s1 = alpha * %s" % leading_c)
print("moment        = alpha * %s" % sp.simplify(moment_c))
print("SVD-to-moment factor:", sp.simplify(leading_c / moment_c))
