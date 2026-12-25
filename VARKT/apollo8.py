"""Аполлон-8 в KSP. Сравнение модели с записью от 21.12.2026."""
from pathlib import Path
import csv
import math
import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "ksp_telemetry_20261221_200147.csv"

R = 600_000.0
MU = 3.5316e12
G0 = 9.80665
H = 5600.0
OMEGA = 174.97 / (R + 91.63)
BURNS = [(0.00, 93.58, 94.10),
         (95.58, 110.94, 111.46),
         (222.17, 320.92, 321.44)]


def density(h):
    if h >= 70_000:
        return 0.0
    return 1.13 * math.exp(-h / H)


def read_flight():
    rows = []
    with DATA.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            t = round(float(row["ut_s"]) - 279.96, 2)
            h = float(row["altitude_m"])
            m = float(row["mass_kg"])
            v = float(row["surface_speed_ms"])
            V = float(row["orbital_speed_ms"])
            point = [t, h, m, v, V]
            if not rows or point != rows[-1]:
                rows.append(point)
    data = np.array(rows)
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError("Проверьте значения и порядок времени в CSV")
    return data


def section(data, start, end):
    t = data[:, 0]
    part = data[(t >= start) & (t <= end)]
    if len(part) == 0 or part[0, 0] != start or part[-1, 0] != end:
        raise ValueError(f"В CSV нет границ участка {start}–{end} с")
    return part


def advance(f, t, y, end, step):
    while end - t > 1e-10:
        dt = min(step, end - t)
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt*k1/2)
        k3 = f(t + dt/2, y + dt*k2/2)
        k4 = f(t + dt, y + dt*k3)
        y = y + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
        t += dt
    return y


def windows(a, start, end):
    t, h, m, v, V = a.T
    r = R + h
    z = OMEGA * r
    w = np.gradient(h, t, edge_order=2)
    u = (V**2 - v**2 - z**2) / (2*z)
    first = t <= 94.10
    w[first] = np.sqrt(np.maximum(0, v[first]**2 - u[first]**2))
    w[0] = 0.0
    U = np.sqrt(np.maximum(0, V**2 - w**2))
    u = U - z
    rho = np.array([density(x) for x in h])
    d = rho * np.hypot(w, u) / (2*m)
    cols = np.array([MU/r**2 - U**2/r, U*w/r, d*w, d*u,
                     G0/m, G0*np.exp(-h/H)/m])
    rows = []
    for i in np.flatnonzero((t >= start) & (t <= end - 4)):
        j = np.searchsorted(t, t[i] + 4 - 1e-8)
        if t[j] > end:
            continue
        span = t[j] - t[i]
        dt = np.diff(t[i:j+1])
        middle = (cols[:, i:j] + cols[:, i+1:j+1]) / 2
        avg = (middle @ dt) / span
        avg[0] += (w[j] - w[i]) / span
        avg[1] += (U[j] - U[i]) / span
        rows.append([(t[i] + t[j]) / 2, *avg])
    return np.array(rows).T


def calibrate(a):
    burns = []
    for k, (start, end, stop) in enumerate(BURNS):
        m1, m2, m3 = np.interp([start, end, stop], a[:, 0], a[:, 2])
        q = (m1 - m2) / (end - start)
        mid, br, bt, cr, ct, f, g = windows(a, start, end)
        if k == 0:
            def residual(p):
                c, isp, loss = p
                acc = np.hypot(br + c*cr, bt + c*ct)
                return acc - q*(isp*f - loss*g)
            fit = least_squares(residual, [15, 310, 15], bounds=(0, np.inf))
            C, I, B = fit.x
        else:
            acc = np.hypot(br + C*cr, bt + C*ct)
            I = np.dot(f, acc) / (q * np.dot(f, f))
            B = 0.0
        theta = np.arctan2(br + C*cr, bt + C*ct)
        on = start
        if k == 2:
            before = np.interp(221.71, a[:, 0], a[:, 2])
            on -= (before - m1) / q
        off = min(stop, end + (m2 - m3) / q)
        mass = m1 + q*(start - on)
        burns.append(dict(q=q, I=I, B=B, on=on, off=off,
                          mass=mass, mid=mid, theta=theta))
    return C, burns


def control(t, h, burn, active):
    elapsed = min(t, burn["off"]) - burn["on"]
    m = burn["mass"] - burn["q"] * elapsed
    if not active:
        return m, 0.0, 0.0
    angle = np.interp(t, burn["mid"], burn["theta"])
    isp = burn["I"] - burn["B"] * math.exp(-h/H)
    return m, G0 * burn["q"] * isp, angle


def ascent(a, C, burns):

    def rhs(t, y):
        h, w, U = y
        r = R + h
        u = U - OMEGA*r
        D = 0.5 * C * density(h) * math.hypot(w, u)
        m, T, angle = control(t, h, burn, active)
        dw = U**2/r - MU/r**2 + (T*math.sin(angle) - D*w)/m
        dU = -U*w/r + (T*math.cos(angle) - D*u)/m
        return np.array([w, dw, dU])

    cuts = sorted(x for b in burns for x in (b["on"], b["off"]))
    t, h, m, v, V = a[0]
    y = np.array([h, 0.0, V])
    result = []
    for target in a[:, 0]:
        ends = [x for x in cuts if t < x < target] + [target]
        for end in ends:
            mid = (t + end) / 2
            burn = max((b for b in burns if b["on"] <= mid), key=lambda b: b["on"])
            active = mid < burn["off"]
            y = advance(rhs, t, y, end, 0.1)
            t = end
        h, w, U = y
        v = math.hypot(w, U - OMEGA*(R + h))
        for b in burns:
            if t >= b["on"]:
                m = control(t, h, b, False)[0]
        result.append([h, v, m])
    return np.array(result)


def coast(a, radius, mu):
    t, h, m, v, V = a.T
    coeff = np.polyfit(t[:12] - t[11], h[:12], 2)
    w = coeff[1]
    r = radius + h[11]
    L = r * math.sqrt(V[11]**2 - w**2)

    def rhs(time, state):
        r, w = state
        return np.array([w, L**2/r**3 - mu/r**2])

    y = np.array([r, w])
    predicted = []
    for i in range(12, len(t)):
        y = advance(rhs, t[i-1], y, t[i], 1.0)
        predicted.append(y[0] - radius)
    return t[12:], h[12:], np.array(predicted)


def plot_row(axes, t, measured, model, name, unit, scale, error_unit):
    left, right = axes
    diff = model - measured
    mae = np.mean(np.abs(diff))
    print(f"{name} | {len(t)} точек | MAE = {mae:.4f} {error_unit}")
    left.plot(t, measured/scale, color="#154877", lw=3, label="KSP")
    left.plot(t, model/scale, "--", color="#dc5b23", lw=1.8, label="Модель")
    left.set_title(f"{name}, {unit}", loc="left")
    right.axhline(0, color="#7890a2", lw=1)
    right.plot(t, diff, color="#00786d", lw=1.7)
    right.set_title(f"Модель − KSP, {error_unit}    |    MAE {mae:.2f}", loc="left")


def chart(title, filename, rows):
    fig, grid = plt.subplots(len(rows), 2, figsize=(13, 3*len(rows)),
                             squeeze=False, layout="constrained")
    fig.suptitle(title, fontsize=17, weight="bold", color="#153552")
    for axes, row in zip(grid, rows):
        plot_row(axes, *row)
        for ax in axes:
            ax.grid(color="#dce5eb", linewidth=0.7)
            ax.set_xlabel("Время от старта, с")
            ax.margins(x=0.01)
    grid[0, 0].legend(loc="best", ncol=2)
    fig.savefig(ROOT / filename, dpi=180)


def main():
    data = read_flight()
    a = section(data, 0.0, 321.44)
    C, burns = calibrate(a)
    simulated = ascent(a, C, burns)
    t = a[:, 0]
    rows = [
        (t, a[:, 1], simulated[:, 0], "Высота", "км", 1000, "м"),
        (t, a[:, 3], simulated[:, 1], "Скорость относительно поверхности", "м/с", 1, "м/с"),
        (t, a[:, 2], simulated[:, 2], "Масса", "т", 1000, "кг"),
    ]
    chart("Аполлон-8   /   Выведение на орбиту Кербина", "01_ascent.png", rows)

    kerbin = section(data, 321.44, 1863.07)
    mun = section(data, 20479.83, 28040.33)
    tk, hk, pk = coast(kerbin, R, MU)
    tm, hm, pm = coast(mun, 200_000.0, 6.51384e10)
    rows = [
        (tk, hk, pk, "Кербин · высота", "км", 1000, "м"),
        (tm, hm, pm, "Муна · высота", "км", 1000, "м"),
    ]
    chart("Аполлон-8   /   Свободное движение на орбитах", "02_orbits.png", rows)
    plt.show()


if __name__ == "__main__":
    main()
