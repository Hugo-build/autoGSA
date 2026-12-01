"""Case II — ten-bar planar truss (linear-elastic direct-stiffness FE model).

Geometry (paper Figure 3; bay width = height = 9.14 m):

    5 ----1---- 3 ----2---- 1          nodes 5 and 6 are pinned supports
    |  \\     /  |  \\     /  |          horizontal members: 1, 2, 3, 4   (area A_h)
    |    7  8   5    9 10   6          vertical members:   5, 6         (area A_v)
    |  /     \\  |  /     \\  |          diagonal members:   7, 8, 9, 10  (area A_d)
    6 ----3---- 4 ----4---- 2

Member list: 1: 5-3, 2: 3-1, 3: 6-4, 4: 4-2, 5: 3-4, 6: 1-2, 7: 5-4, 8: 6-3, 9: 1-4, 10: 3-2.
Loads: independent downward loads P2 at node 2 and P4 at node 4 (the classic loading).
K(u) x = F(u) is solved for every sample (batched). Quantity of interest: the downward
vertical displacement of the free tip node 2, in millimetres.

Inputs (columns): A_h [m^2], A_v [m^2], A_d [m^2], E [GPa], P4 [kN], P2 [kN].
"""
import numpy as np

W = 9.14
NODES = np.array([[2 * W, W], [2 * W, 0.0], [W, W], [W, 0.0], [0.0, W], [0.0, 0.0]])  # nodes 1..6
MEMBERS = [(5, 3), (3, 1), (6, 4), (4, 2), (3, 4), (1, 2), (5, 4), (6, 3), (1, 4), (3, 2)]
GROUP = [0, 0, 0, 0, 1, 1, 2, 2, 2, 2]  # 0: horizontal, 1: vertical, 2: diagonal
FREE_NODES = [1, 2, 3, 4]               # nodes 5 and 6 are pinned
DOF = {n: (2 * k, 2 * k + 1) for k, n in enumerate(FREE_NODES)}
NDOF = 8


def _member_geometry():
    """Per member: length and the 8-vector b with axial elongation = b . x (free DOFs only)."""
    out = []
    for i, j in MEMBERS:
        d = NODES[j - 1] - NODES[i - 1]
        L = float(np.hypot(*d))
        c, s = d / L
        b = np.zeros(NDOF)
        if i in DOF:
            b[list(DOF[i])] -= (c, s)
        if j in DOF:
            b[list(DOF[j])] += (c, s)
        out.append((L, b))
    return out


GEOM = _member_geometry()
# Group stiffness matrices per unit area and unit modulus: G_g = sum_{e in g} b_e b_e^T / L_e
G = np.zeros((3, NDOF, NDOF))
for g, (L, b) in zip(GROUP, GEOM):
    G[g] += np.outer(b, b) / L


def solve(X):
    """Return nodal displacements (n, 8) in metres for input matrix X (n, 6)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Ah, Av, Ad, E_gpa, P4, P2 = X.T
    E = E_gpa * 1e9
    K = E[:, None, None] * (Ah[:, None, None] * G[0] + Av[:, None, None] * G[1] + Ad[:, None, None] * G[2])
    F = np.zeros((X.shape[0], NDOF))
    F[:, DOF[2][1]] = -P2 * 1e3
    F[:, DOF[4][1]] = -P4 * 1e3
    return np.linalg.solve(K, F[:, :, None])[:, :, 0], K, F


def evaluate(X):
    """Downward tip displacement at node 2 [mm]."""
    u, _, _ = solve(X)
    return -u[:, DOF[2][1]] * 1e3


def member_forces(X):
    u, _, _ = solve(X)
    X = np.atleast_2d(np.asarray(X, dtype=float))
    areas = X[:, :3][:, GROUP]
    E = X[:, 3:4] * 1e9
    elong = np.stack([u @ b for _, b in GEOM], axis=1)
    lengths = np.array([L for L, _ in GEOM])
    return E * areas * elong / lengths  # axial force [N], tension positive


def model_checks():
    x0 = np.array([[0.019354, 0.019354, 0.019354, 68.9, 444.8, 444.8]])  # 30 in^2, 68.9 GPa, 100 kip
    u, K, F = solve(x0)
    N = member_forces(x0)[0]
    lengths = np.array([L for L, _ in GEOM])
    work = 0.5 * float(F[0] @ u[0])
    energy = 0.5 * float(np.sum(N ** 2 * lengths / (68.9e9 * 0.019354)))
    resid = float(np.linalg.norm(K[0] @ u[0] - F[0]) / np.linalg.norm(F[0]))
    x2 = x0.copy(); x2[0, 4:] *= 2
    x3 = x0.copy(); x3[0, 3] *= 2
    d0, d2, d3 = evaluate(x0)[0], evaluate(x2)[0], evaluate(x3)[0]
    return [
        {"name": "equilibrium residual |Kx - F| / |F| < 1e-10", "passed": bool(resid < 1e-10), "detail": f"{resid:.2e}"},
        {"name": "external work equals member strain energy", "passed": bool(abs(work - energy) / energy < 1e-10),
         "detail": f"work {work:.6g} J, energy {energy:.6g} J"},
        {"name": "displacement linear in load (x2)", "passed": bool(abs(d2 / d0 - 2) < 1e-10), "detail": f"ratio {d2 / d0:.12f}"},
        {"name": "displacement inversely proportional to E", "passed": bool(abs(d0 / d3 - 2) < 1e-10), "detail": f"ratio {d0 / d3:.12f}"},
        {"name": "nominal tip displacement (30 in^2, 68.9 GPa, 444.8 kN at nodes 2 and 4)", "passed": bool(d0 > 0),
         "detail": f"{d0:.6f} mm"},
    ]
