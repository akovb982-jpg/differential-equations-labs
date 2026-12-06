"""
Лабораторна робота №1, задача 2, варіант 2.
y' = g(y) = y^2 - 2y - 3 = (y - 3)(y + 1)

Запуск:  python t2.py          (показати графіки)
         python t2.py --save   (ще й зберегти task2.png)
"""
import sys
import math

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

Y1, Y2 = -1.0, 3.0  


def g(y):
    return y**2 - 2 * y - 3


def y_exact(x, y0):
    """y(x, y0) = [3(y0+1) + (y0-3)e^{4x}] / [(y0+1) - (y0-3)e^{4x}]"""
    e = np.exp(4 * np.asarray(x, dtype=float))
    return (3 * (y0 + 1) + (y0 - 3) * e) / ((y0 + 1) - (y0 - 3) * e)


def x_star(y0):
    """Вертикальна асимптота (існує лише при y0 < -1 або y0 > 3)."""
    return 0.25 * math.log((y0 + 1) / (y0 - 3))


def interval(y0):
    if Y1 <= y0 <= Y2:
        return "(-inf, +inf)"
    if y0 > Y2:
        return f"(-inf, {x_star(y0):.4f})"
    return f"({x_star(y0):.4f}, +inf)"

print("=" * 64)
print("Задача 2, варіант 2:  y' = y^2 - 2y - 3 = (y - 3)(y + 1)")
print("=" * 64)

print("1) Векторне поле на прямій y: вектор від y0 до y0 + g(y0)")
for y0 in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
    gv = g(y0)
    s = "вектора немає (нуль g)" if gv == 0 else f"вектор [{y0}, {y0 + gv}]"
    print(f"   y0 = {y0:+d}:  g = {gv:+3d}   {s}")
print()

print("2) Нулі g: y1 = -1, y2 = 3 (сталі розв'язки y = -1, y = 3).")
print("   Зростання (g > 0): y < -1 або y > 3;  спадання (g < 0): -1 < y < 3.")
print("   y'' = g'(y) g(y) = (2y - 2)(y - 3)(y + 1) = 0  =>  точка перегину y = 1")
print("   (y = -1, y = 3 — сталі розв'язки, не перегини).")
print("   Опуклість вниз (y''>0): -1 < y < 1 або y > 3;  вгору (y''<0): y < -1 або 1 < y < 3.")
print("   y = -1: g'(-1) = -4 < 0 — стійка рівновага;  y = 3: g'(3) = 4 > 0 — нестійка.\n")

print("3) Відокремлення змінних:  dy / ((y-3)(y+1)) = dx,")
print("   1/((y-3)(y+1)) = (1/4) [1/(y-3) - 1/(y+1)]")
print("   (1/4) ln|(y-3)/(y+1)| = x + C   =>   (y-3)/(y+1) = K e^{4x},  K = (y0-3)/(y0+1)")
print("   y(x, y0) = [3(y0+1) + (y0-3) e^{4x}] / [(y0+1) - (y0-3) e^{4x}]")

x, c = sp.symbols("x y0")
ys = (3 * (c + 1) + (c - 3) * sp.exp(4 * x)) / ((c + 1) - (c - 3) * sp.exp(4 * x))
resid = sp.simplify(sp.diff(ys, x) - (ys**2 - 2 * ys - 3))
print(f"   Перевірка підстановкою: y' - g(y) = {resid},  y(0) = {sp.simplify(ys.subs(x, 0))}")
print("   Інтервал існування I_{y0}:")
print("   * y0 = -1 або y0 = 3: сталий розв'язок, I = (-inf, +inf);")
print("   * -1 < y0 < 3: знаменник не обертається в 0, I = (-inf, +inf),")
print("     y -> 3 при x -> -inf, y -> -1 при x -> +inf;")
print("   * y0 > 3:  x* = (1/4) ln((y0+1)/(y0-3)) > 0,  I = (-inf, x*),  y -> +inf при x -> x*-;")
print("   * y0 < -1: x* = (1/4) ln((y0+1)/(y0-3)) < 0,  I = (x*, +inf),  y -> -inf при x -> x*+.")
print("   Вертикальна асимптота x = x* проходить через точку (x*, 0) осі Ox:")
for y0 in (-3, -2, -1.5, 3.5, 4, 5):
    print(f"     y0 = {y0:+}: x* = {x_star(y0):+.4f}, точка ({x_star(y0):+.4f}, 0),  I = {interval(y0)}")
print()

print("5) Старший коефіцієнт '+'  =>  b = y1 = -1 (стійка рівновага), I = (-inf, -1), J = (-1, 3).")
print("   y(x, -1/2) = (3 - 7u)/(1 + 7u),   y(x, -3/2) = (-3 - 9u)/(9u - 1),   u = e^{4x}")
print("   y(x,-1/2) + 1 = 4/(1+7u),   y(x,-3/2) + 1 = -4/(9u-1)")
print("   Різниця d(x) = 4/(1+7u) + 4/(9u-1) = 64u / ((1+7u)(9u-1))")
print("   d < 10^-3  <=>  63u^2 - 63998u - 1 > 0")
u_star = (63998 + math.sqrt(63998**2 + 4 * 63)) / 126
X5 = math.log(u_star) / 4
print(f"   u > (63998 + sqrt(63998^2 + 252)) / 126 = {u_star:.6f}")
print(f"   x > ln(u)/4 = {X5:.6f}  (≈ {X5:.4f})")
d = lambda t: y_exact(t, -0.5) - y_exact(t, -1.5)
print(f"   Контроль: d({X5:.4f}) = {d(X5):.3e},  d({X5 - 0.01:.4f}) = {d(X5 - 0.01):.3e},"
      f"  d(0) = {d(0.0):.4f}")
print("=" * 64)
fig, axs = plt.subplots(1, 3, figsize=(20, 9.5),
                        gridspec_kw={"width_ratios": [0.8, 1.4, 1.2]})

ax = axs[0]
ax.axvline(0, color="black", lw=1.2)
ax.axhspan(-6, Y1, color="#b8e6b8", alpha=0.5, label="зростання: $y<-1$, $y>3$")
ax.axhspan(Y2, 18, color="#b8e6b8", alpha=0.5)
ax.axhspan(Y1, Y2, color="#f5c2c2", alpha=0.5, label="спадання: $-1<y<3$")
pts = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
for i, y0 in enumerate(pts):
    gv = g(y0)
    xo = -0.4 + 0.1 * i                     
    ax.plot([0, xo], [y0, y0], ":", color="gray", lw=0.8)
    if gv == 0:
        ax.plot(0, y0, "o", color="black", ms=8, zorder=5)
    else:
        ax.annotate("", xy=(xo, y0 + gv), xytext=(xo, y0),
                    arrowprops=dict(arrowstyle="-|>", color="blue" if gv > 0 else "red", lw=1.6))
        ax.plot(xo, y0, ".", color="black", ms=6)
ax.plot([], [], color="blue", label="вектор $g(y_0)>0$")
ax.plot([], [], color="red", label="вектор $g(y_0)<0$")
ax.plot([], [], "o", color="black", label="нулі $g$: $y=-1,\\ y=3$")
ax.axhline(1, color="magenta", ls="--", lw=1.5, label="перегин: $y=1$")
ax.set_xlim(-0.8, 0.8)
ax.set_ylim(-6, 18)
ax.set_xticks([])
ax.set_yticks(range(-6, 19, 2))
ax.set_ylabel("y")
ax.set_title("1–2) Векторне поле на прямій y\n(вектор від $y_0$ до $y_0+g(y_0)$)")
ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=1)
ax.grid(True, axis="y", ls=":")

ax = axs[1]
xs = np.linspace(-2, 2, 4001)
groups = [
    ("$y_0<-1$", [-1.5, -2, -3, -5], plt.cm.Blues),
    ("$-1\\leq y_0\\leq 3$", [-0.5, 0, 0.5, 1, 1.5, 2, 2.5], plt.cm.Greens),
    ("$y_0>3$", [3.5, 4, 5, 7], plt.cm.Oranges),
]
for title, vals, cmap in groups:
    for j, y0 in enumerate(vals):
        y = y_exact(xs, y0)
        if y0 > Y2:
            y[xs >= x_star(y0)] = np.nan
        elif y0 < Y1:
            y[xs <= x_star(y0)] = np.nan
        col = cmap(0.45 + 0.5 * j / max(len(vals) - 1, 1))
        ax.plot(xs, y, color=col, lw=2, label=f"{title}: $y_0={y0:g}$" if j in (0, len(vals) - 1) else None)
        if y0 > Y2 or y0 < Y1:
            ax.axvline(x_star(y0), color=col, ls=":", lw=1)
ax.axhline(Y1, color="black", lw=2.5, label="сталий розв'язок $y=-1$ (стійкий)")
ax.axhline(Y2, color="black", lw=2.5, ls="--", label="сталий розв'язок $y=3$ (нестійкий)")
ax.axhline(1, color="magenta", ls="--", lw=1.5, label="лінія перегинів $y=1$")
ax.plot([], [], ":", color="gray", label="вертикальні асимптоти $x^*$")
ax.set_xlim(-2, 2)
ax.set_ylim(-6, 8)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("4) Розв'язки $y(x, y_0)$ для $y_0<-1$, $-1\\leq y_0\\leq 3$, $y_0>3$")
ax.grid(True, ls=":")
ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)

ax = axs[2]
xc = np.linspace(0, 2.5, 1500)
ax.plot(xc, y_exact(xc, -0.5), color="tab:green", lw=2.2, label="$y(x,\\,-1/2)$  ($b+1/2$)")
ax.plot(xc, y_exact(xc, -1.5), color="tab:blue", lw=2.2, label="$y(x,\\,-3/2)$  ($b-1/2$)")
ax.axhline(-1, color="black", lw=1.5, label="$b=-1$")
ax.axvline(X5, color="red", ls="--", lw=1.5, label=f"$x \\approx {X5:.4f}$: різниця $<10^{{-3}}$")
ax.set_ylim(-1.6, -0.4)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("5) $I=(-\\infty,-1)$, $J=(-1,3)$, $b=-1$")
ax.grid(True, ls=":")
ax.legend(fontsize=9, loc="upper right")
ins = ax.inset_axes([0.45, 0.08, 0.5, 0.35])
ins.semilogy(xc, d(xc), color="purple", label="$d(x)$")
ins.axhline(1e-3, color="gray", ls=":")
ins.axvline(X5, color="red", ls="--")
ins.set_title("різниця $d(x)$ (лог. шкала)", fontsize=8)
ins.tick_params(labelsize=7)

fig.suptitle("Задача 2 (варіант 2):  $y' = y^2 - 2y - 3$", fontsize=15)
fig.tight_layout()

if "--save" in sys.argv:
    fig.savefig("task2.png", dpi=150, bbox_inches="tight")
    print("Збережено task2.png")
plt.show()
