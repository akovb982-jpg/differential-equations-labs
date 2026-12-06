"""
Лабораторна робота №1, задача 1, варіант 2.
y' = f(x, y) = y^2 - x

Запуск:  python t1.py          (показати графік)
         python t1.py --save   (ще й зберегти task1.png)
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp


def f(x, y):
    return y**2 - x


def ypp(x, y):
    return -1 + 2 * y * f(x, y)

print("=" * 64)
print("Задача 1, варіант 2:  y' = y^2 - x")
print("=" * 64)
print("f_x = -1,  f_y = 2y")
print("y'' = f_x + f_y * f = -1 + 2y(y^2 - x)\n")

print("1) Поле напрямків: вектори (1, f(m, n/2)), m = -6..6, n = -10..10.\n")

print("2) Ізокліни y' = k:  y^2 - x = k  =>  x = y^2 - k")
for k in (-1.5, -1, -0.5, 0.5, 1, 1.5):
    print(f"   k = {k:+.1f}:  x = y^2 {(-k):+.1f}")
print("   (сім'я парабол, зсунутих уздовж осі Ox; k = 0 дає x = y^2)\n")

print("3) Зростання: y' > 0  <=>  x < y^2  (зовні параболи x = y^2)")
print("   Спадання:  y' < 0  <=>  x > y^2  (всередині параболи)\n")

print("4) Точки максимуму: y' = 0  =>  x = y^2.")
print("   На цій кривій y'' = f_x = -1 < 0, тому КОЖНА точка параболи x = y^2")
print("   є точкою максимуму. Множина точок максимуму: {(x, y): x = y^2}.")
print("   Точок мінімуму немає.\n")

print("5) Опуклість вгору: y'' < 0  <=>  2y(y^2 - x) < 1:")
print("   при y > 0:  x > y^2 - 1/(2y);  при y = 0: завжди (y'' = -1);")
print("   при y < 0:  x < y^2 - 1/(2y)")
print("   (смуга між двома гілками кривої перегину, що містить вісь Ox).")
print("   Опуклість вниз: y'' > 0 — решта площини (поза цією смугою):")
print("   при y > 0:  x < y^2 - 1/(2y);  при y < 0:  x > y^2 - 1/(2y).\n")

print("6) Точки перегину: y'' = 0  <=>  2y(y^2 - x) = 1")
print("   y = 0 не підходить (дає -1 = 0), тож  x = y^2 - 1/(2y),  y != 0.")
print("   Дві гілки з асимптотою y = 0 (x -> -inf при y -> 0+, x -> +inf при y -> 0-).\n")

print("7) Інтегральні криві через (0,-2), (0,0), (0,1) — чисельно (solve_ivp, RK45).")

XMIN, XMAX, YMIN, YMAX = -6.5, 6.5, -5.5, 5.5

plt.rcParams["hatch.color"] = "#777777"
fig, ax = plt.subplots(figsize=(14, 11))

yy = np.linspace(YMIN, YMAX, 800)
ax.fill_betweenx(yy, XMIN, np.minimum(yy**2, XMAX), color="#b8e6b8", alpha=0.45, zorder=0)
ax.fill_betweenx(yy, np.minimum(yy**2, XMAX), XMAX, color="#f5c2c2", alpha=0.45, zorder=0)

xg = np.linspace(XMIN, XMAX, 800)
yg = np.linspace(YMIN, YMAX, 800)
Xg, Yg = np.meshgrid(xg, yg)
Z = ypp(Xg, Yg)
ax.contourf(Xg, Yg, Z, levels=[-np.inf, 0], colors="none", hatches=["////"], zorder=1)
ax.contourf(Xg, Yg, Z, levels=[0, np.inf], colors="none", hatches=[".."], zorder=1)

m = np.arange(-6, 7)
n = np.arange(-10, 11)
M, Nn = np.meshgrid(m, n / 2)
U = np.ones_like(M, dtype=float)
V = f(M, Nn)
L = np.hypot(U, V)
ax.quiver(M, Nn, U / L, V / L, color="black", angles="xy", scale_units="xy",
          scale=2.4, width=0.0022, zorder=4)

iso_colors = {-1.5: "#1f77b4", -1: "#17becf", -0.5: "#2ca02c",
              0.5: "#bcbd22", 1: "#ff7f0e", 1.5: "#8c564b"}
for k, c in iso_colors.items():
    ax.plot(yy**2 - k, yy, "--", color=c, lw=1.4, zorder=3)

ax.plot(yy**2, yy, color="red", lw=3, zorder=5)

for yb in (np.linspace(0.02, YMAX, 400), np.linspace(YMIN, -0.02, 400)):
    ax.plot(yb**2 - 1 / (2 * yb), yb, color="magenta", lw=2.5, zorder=5)

def blow_up(x, y):
    return abs(y[0]) - 10
blow_up.terminal = True

curve_colors = {(0, -2): "#0033cc", (0, 0): "#006400", (0, 1): "#9400d3"}
for (x0, y0), c in curve_colors.items():
    xs, ys = [], []
    for x_end in (XMIN, XMAX):
        sol = solve_ivp(lambda x, y: f(x, y), (x0, x_end), [y0], events=blow_up,
                        max_step=0.01, rtol=1e-9, atol=1e-11)
        xs.append(sol.t)
        ys.append(sol.y[0])
        if sol.t_events[0].size:
            print(f"   крива через ({x0},{y0}): |y| > 10 при x ≈ {sol.t_events[0][0]:.3f}"
                  " (розв'язок «вибухає», вертикальна асимптота поруч)")
    x_all = np.concatenate((xs[0][::-1], xs[1][1:]))
    y_all = np.concatenate((ys[0][::-1], ys[1][1:]))
    ax.plot(x_all, y_all, color=c, lw=3, zorder=6)
    ax.plot(x0, y0, "o", color=c, ms=8, mec="black", zorder=7)
print("=" * 64)

ax.set_xlim(XMIN, XMAX)
ax.set_ylim(YMIN, YMAX)
ax.set_xlabel("x", fontsize=13)
ax.set_ylabel("y", fontsize=13)
ax.set_title("Задача 1 (варіант 2):  $y' = y^2 - x$", fontsize=15)
ax.grid(True, ls=":", alpha=0.6)

legend = [
    Line2D([], [], color="black", marker=r"$\rightarrow$", ls="", ms=12,
           label="1) Поле напрямків у точках (m, n/2)"),
]
legend += [Line2D([], [], color=c, ls="--", lw=1.4, label=f"2) Ізокліна k = {k:+g}: $x = y^2 {(-k):+g}$")
           for k, c in iso_colors.items()]
legend += [
    mpatches.Patch(color="#b8e6b8", alpha=0.7, label="3) Зростання: $x < y^2$"),
    mpatches.Patch(color="#f5c2c2", alpha=0.7, label="3) Спадання: $x > y^2$"),
    Line2D([], [], color="red", lw=3, label="4) Точки максимуму: $x = y^2$"),
    mpatches.Patch(facecolor="none", edgecolor="#777777", hatch="////",
                   label="5) Опуклість вгору: $y'' < 0$"),
    mpatches.Patch(facecolor="none", edgecolor="#777777", hatch="..",
                   label="5) Опуклість вниз: $y'' > 0$"),
    Line2D([], [], color="magenta", lw=2.5, label="6) Точки перегину: $x = y^2 - 1/(2y)$"),
]
legend += [Line2D([], [], color=c, lw=3, marker="o", mec="black",
                  label=f"7) Інтегральна крива через ({x0}, {y0})")
           for (x0, y0), c in curve_colors.items()]
ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=10)
fig.tight_layout()

if "--save" in sys.argv:
    fig.savefig("task1.png", dpi=150, bbox_inches="tight")
    print("Збережено task1.png")
plt.show()
