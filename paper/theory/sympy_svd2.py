"""Schur-complement derivation of the second singular value.

Uses the Schur complement of the dominant matrix entry to derive the leading
second singular-value ratio, confirming the factor of two over the 1/16 moment.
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

M11 = (1 + alpha * cy * cz) * Gy * Gz
M12 = sp.simplify(alpha * cy * Gy * Pz)
M21 = sp.simplify(alpha * cz * Py * Gz)
M22 = alpha * Py * Pz
print("M12 =", M12)
print("M22 =", M22)

schur = sp.simplify(M22 - M21 * M12 / M11)
s1 = sp.simplify(M11)
leading = sp.series(schur / s1, alpha, 0, 2).removeO()
print("leading s2/s1 =", sp.simplify(leading))
print("coefficient on 1/(sy^2 sz^2) =",
      sp.simplify(leading * sigma_y ** 2 * sigma_z ** 2))
print("moment (1/16) times this -> factor", sp.simplify(
    (leading * sigma_y ** 2 * sigma_z ** 2) * 16))
