# ============================================================
# Beam analysis (exact piecewise formulas)
# Simply supported beam (L=8 m)
# Loads:
#   - UDL = 200 N/m from 0 to 4 m
#   - Point load = 3000 N at x = 4 m
#
# This script uses piecewise closed-form expressions for V(x) and M(x)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# INPUT
# ----------------------------
L = 8.0        # beam length (m)
w = 200.0      # UDL intensity (N/m) from 0 to 4 m
P = 3000.0     # concentrated load at x = 4 m
a = 4.0        # position of concentrated load (m)
udl_start = 0.0
udl_end = 4.0

# ----------------------------
# REACTIONS (equilibrium)
# ----------------------------
W_udl = w * (udl_end - udl_start)    # total UDL resultant
x_udl = 0.5 * (udl_start + udl_end)  # centroid of UDL (2 m)

# Moments about A: RB*L = W_udl*x_udl + P*a
RB = (W_udl * x_udl + P * a) / L
RA = W_udl + P - RB

print("===== SUPPORT REACTIONS =====")
print(f"RA = {RA:.2f} N (upward)")
print(f"RB = {RB:.2f} N (upward)")

# ----------------------------
# PIECEWISE EXPRESSIONS
# For 0 <= x <= 4:
#   V(x) = RA - w*x
#   M(x) = RA*x - w*x^2/2
# For 4 < x <= 8:
#   V(x) = RA - w*4 - P
#   M(x) = RA*x - W_udl*(x - x_udl) - P*(x - a)
#        = RA*x - (w*4)*(x - 2) - P*(x - 4)
# ----------------------------
x = np.linspace(0, L, 801)
V = np.zeros_like(x)
M = np.zeros_like(x)

for i, xi in enumerate(x):
    if xi <= udl_end + 1e-12:  # 0 <= xi <= 4
        V[i] = RA - w * xi
        M[i] = RA * xi - (w * xi**2) / 2.0
    else:  # 4 < xi <= 8
        V[i] = RA - W_udl - P
        M[i] = RA * xi - W_udl * (xi - x_udl) - P * (xi - a)

# Round very small numerical noise to zero where appropriate
M[np.isclose(M, 0.0, atol=1e-8)] = 0.0
V[np.isclose(V, 0.0, atol=1e-8)] = 0.0

# ----------------------------
# KEY POINTS & EXTREMA
# ----------------------------
key_points = [0.0, 4.0, 8.0]
print("\n===== KEY VALUES =====")
for xp in key_points:
    Vp = np.interp(xp, x, V)
    Mp = np.interp(xp, x, M)
    print(f"x = {xp:.1f} m:  V = {Vp:.2f} N,   M = {Mp:.2f} N·m")

# maximum (absolute) moment location (search on grid)
imax = np.argmax(np.abs(M))
x_maxM = x[imax]
M_max = M[imax]
print(f"\nMaximum |M| (on computed grid): x = {x_maxM:.3f} m, M = {M_max:.2f} N·m")

# ----------------------------
# PLOTS
# ----------------------------
plt.figure(figsize=(10,3))
plt.plot(x, V, lw=2, label='V(x) (N)')
plt.axhline(0, color='black', lw=0.8)
plt.scatter(key_points, [np.interp(k,x,V) for k in key_points], color='red')
for k in key_points:
    plt.text(k, np.interp(k,x,V)+150, f"{np.interp(k,x,V):.0f} N", ha='center', color='red')
plt.title("Shear Force Diagram (positive up)")
plt.xlabel("x (m)")
plt.ylabel("V (N)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,3))
plt.plot(x, M, lw=2, color='orange', label='M(x) (N·m)')
plt.axhline(0, color='black', lw=0.8)
plt.scatter([x_maxM], [M_max], color='purple', zorder=5)
plt.text(x_maxM, M_max + max(abs(M))/40, f"Max M = {M_max:.1f} N·m\nx={x_maxM:.2f} m",
         ha='center', color='purple', fontsize=9)
for k in key_points:
    plt.scatter(k, np.interp(k,x,M), color='red')
    plt.text(k, np.interp(k,x,M) + max(abs(M))/60, f"{np.interp(k,x,M):.0f}", ha='center', color='red')
plt.title("Bending Moment Diagram (positive = sagging)")
plt.xlabel("x (m)")
plt.ylabel("M (N·m)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
