"""Case III — single-degree-of-freedom mass-spring-damper under harmonic excitation.

    m x'' + c x' + k x = F0 sin(omega t),   x(0) = 0, x'(0) = 0,   0 <= t <= T

A simple floating-vessel-like dynamic ODE model. The ODE is integrated with a
fixed-step classical Runge-Kutta (RK4) scheme, vectorised over samples. The
quantity of interest is the maximum absolute displacement over the window,
Y_max = max_t |x(t)| [m] (paper Eq. 28), which includes the start-up transient.

Inputs (columns): m [kg], c [N s/m], k [N/m], F0 [N], omega [rad/s].
Nominal natural frequency sqrt(k/m) = 10 rad/s lies inside the omega range [8, 12].
"""
import numpy as np

T_END = 20.0   # s
DT = 0.005     # s  (>= 100 steps per forcing period for omega <= 12.6 rad/s)
CHUNK = 20000  # samples integrated at once (memory bound)


def simulate(X, t_end=T_END, dt=DT, keep_history=False):
    """Integrate all samples; return (Y_max, t, x_history or None)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    m, c, k, F0, w = X.T
    n_steps = int(round(t_end / dt))
    x = np.zeros(X.shape[0]); v = np.zeros(X.shape[0]); ymax = np.zeros(X.shape[0])
    hist = [x.copy()] if keep_history else None
    inv_m = 1.0 / m

    def acc(t, x, v):
        return (F0 * np.sin(w * t) - c * v - k * x) * inv_m

    for s in range(n_steps):
        t = s * dt
        k1x, k1v = v, acc(t, x, v)
        k2x, k2v = v + 0.5 * dt * k1v, acc(t + 0.5 * dt, x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)
        k3x, k3v = v + 0.5 * dt * k2v, acc(t + 0.5 * dt, x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)
        k4x, k4v = v + dt * k3v, acc(t + dt, x + dt * k3x, v + dt * k3v)
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        np.maximum(ymax, np.abs(x), out=ymax)
        if keep_history:
            hist.append(x.copy())
    t = np.arange(n_steps + 1) * dt
    return ymax, t, (np.array(hist) if keep_history else None)


def evaluate(X):
    """Maximum absolute displacement Y_max [m] over [0, T]."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = np.empty(X.shape[0])
    for i in range(0, X.shape[0], CHUNK):
        out[i:i + CHUNK] = simulate(X[i:i + CHUNK])[0]
    return out


def exact_response(params, t):
    """Closed-form x(t) for zero initial conditions (underdamped case)."""
    m, c, k, F0, w = params
    wn = np.sqrt(k / m); zeta = c / (2 * np.sqrt(k * m)); wd = wn * np.sqrt(1 - zeta ** 2)
    amp = F0 / np.hypot(k - m * w ** 2, c * w)
    phi = np.arctan2(c * w, k - m * w ** 2)
    c1 = amp * np.sin(phi)
    c2 = (zeta * wn * c1 - amp * w * np.cos(phi)) / wd
    return amp * np.sin(w * t - phi) + np.exp(-zeta * wn * t) * (c1 * np.cos(wd * t) + c2 * np.sin(wd * t))


def model_checks():
    checks = []
    for p in ([1.0, 1.2, 100.0, 10.0, 10.0], [1.05, 0.8, 90.0, 11.0, 8.0], [0.95, 1.6, 115.0, 9.0, 12.0]):
        ymax, t, hist = simulate([p], keep_history=True)
        ref = exact_response(p, t)
        err = float(np.max(np.abs(hist[:, 0] - ref)) / np.max(np.abs(ref)))
        checks.append({"name": f"RK4 vs closed form, (m,c,k,F0,w)={tuple(p)}", "passed": bool(err < 1e-5),
                       "detail": f"max rel. error {err:.2e}; Y_max {ymax[0]:.6f} m vs {np.max(np.abs(ref)):.6f} m"})
    y1 = evaluate([[1.0, 1.2, 100.0, 10.0, 10.0]])[0]
    y2 = evaluate([[1.0, 1.2, 100.0, 20.0, 10.0]])[0]
    checks.append({"name": "Y_max linear in F0", "passed": bool(abs(y2 / y1 - 2) < 1e-12), "detail": f"ratio {y2 / y1:.12f}"})
    return checks
