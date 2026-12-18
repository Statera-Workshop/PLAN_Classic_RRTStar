"""plan_classic.py - classical planners and controllers (no learning), first-pass check (S-run, CPU).

    python p1/plan_classic.py --model astar
Planners (100 test maps, 64 x 64, random rectangles, seed 778, start-goal >= 25 cells apart, same maps as MPNet):
  astar, dijkstra       8-connected grid search
  rrt, rrtstar, prm     continuous sampling planners with segment collision checks (budget 3000 samples)
  metric: success rate (path found and collision-free); reference: the straight start-goal segment.
  notes: mean path length relative to A*.
Controllers (track a reference path from a 1 m initial offset, with a constant disturbance and noise):
  pid, lqr, mpc         2D double integrator tracking a figure-8 (dt 0.05 s, 600 steps; MPC = horizon-20
                        finite-horizon LQ with input saturation, re-solved every step)
  purepursuit, stanley  kinematic bicycle (wheelbase 2.7 m, 5 m/s) following a sine road
  metric: RMS tracking (cross-track) error; reference: the same reference inputs without feedback (open loop).
Pass: success above the reference and >= 0.8 (planners) / RMS error below the open loop (controllers).
"""
import argparse
import heapq
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, seed_all  # noqa: E402
from plan_learn import ACT, mpnet_envs, segment_free  # noqa: E402

PLANNERS = ["astar", "dijkstra", "rrt", "rrtstar", "prm"]
CONTROLLERS = ["pid", "lqr", "mpc", "purepursuit", "stanley"]


def grid_search(occ, s, g, heur):
    n = occ.shape[0]
    h = (lambda c: np.hypot(c[0] - g[0], c[1] - g[1])) if heur else (lambda c: 0.0)
    best, par, q = {s: 0.0}, {s: None}, [(h(s), 0.0, s)]
    while q:
        _, c, u = heapq.heappop(q)
        if u == g:
            p = [u]
            while par[p[-1]] is not None:
                p.append(par[p[-1]])
            return p[::-1]
        if c > best[u]:
            continue
        for di, dj in ACT:
            v = (u[0] + di, u[1] + dj)
            if 0 <= v[0] < n and 0 <= v[1] < n and not occ[v]:
                nc = c + (1.4142 if di and dj else 1.0)
                if nc < best.get(v, np.inf):
                    best[v], par[v] = nc, u
                    heapq.heappush(q, (nc + h(v), nc, v))
    return None


def free_pt(occ, p):
    i, j = np.round(p).astype(int)
    return 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and not occ[i, j]


def rrt(occ, s, g, rng, star=False, n=3000, step=3.0):
    V, P, C = [np.array(s, float)], [-1], [0.0]
    g = np.array(g, float)
    goal_i = None
    for _ in range(n):
        x = g if rng.random() < 0.05 else rng.uniform(0, occ.shape[0] - 1, 2)
        A = np.array(V)
        k = int(np.argmin(((A - x) ** 2).sum(1)))
        d = x - A[k]
        nd = np.linalg.norm(d)
        new = A[k] + (d / nd * min(step, nd) if nd > 0 else 0)
        if not free_pt(occ, new) or not segment_free(occ, A[k], new):
            continue
        par, cost = k, C[k] + np.linalg.norm(new - A[k])
        if star:
            near = np.nonzero(((A - new) ** 2).sum(1) < 36)[0]
            for m in near:
                c = C[m] + np.linalg.norm(new - A[m])
                if c < cost and segment_free(occ, A[m], new):
                    par, cost = m, c
        V.append(new)
        P.append(par)
        C.append(cost)
        i = len(V) - 1
        if star:
            for m in near:
                c = cost + np.linalg.norm(A[m] - new)
                if c < C[m] and segment_free(occ, new, A[m]):
                    P[m], C[m] = i, c
        if np.linalg.norm(new - g) < step and segment_free(occ, new, g):
            if goal_i is None or cost + np.linalg.norm(new - g) < C[goal_i] + np.linalg.norm(V[goal_i] - g):
                goal_i = i
            if not star:
                break
    if goal_i is None:
        return None
    p, i = [g], goal_i
    while i != -1:
        p.append(V[i])
        i = P[i]
    return p[::-1]


def prm(occ, s, g, rng, n=600, rad=10.0):
    pts = [np.array(s, float), np.array(g, float)]
    while len(pts) < n:
        x = rng.uniform(0, occ.shape[0] - 1, 2)
        if free_pt(occ, x):
            pts.append(x)
    A = np.array(pts)
    D = np.linalg.norm(A[:, None] - A[None], axis=2)
    best, par, q = {0: 0.0}, {0: None}, [(0.0, 0)]
    while q:
        c, u = heapq.heappop(q)
        if u == 1:
            p = [1]
            while par[p[-1]] is not None:
                p.append(par[p[-1]])
            return [A[i] for i in p[::-1]]
        if c > best[u]:
            continue
        for v in np.nonzero((D[u] < rad) & (D[u] > 0))[0]:
            nc = c + D[u, v]
            if nc < best.get(v, np.inf) and segment_free(occ, A[u], A[v]):
                best[v], par[v] = nc, u
                heapq.heappush(q, (nc, v))
    return None


def length(p):
    p = np.array(p, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def valid(occ, p):
    return all(segment_free(occ, np.array(p[i], float), np.array(p[i + 1], float)) for i in range(len(p) - 1))


def run_planner(model):
    envs = mpnet_envs(100, 778)
    rng = np.random.default_rng(777)
    ok, rel, straight = 0, [], 0
    for occ, s, g, _ in envs:
        straight += segment_free(occ, s, g)
        if model in ("astar", "dijkstra"):
            p = grid_search(occ, s, g, model == "astar")
        elif model == "prm":
            p = prm(occ, s, g, rng)
        else:
            p = rrt(occ, s, g, rng, star=model == "rrtstar")
        if p is not None and valid(occ, p):
            ok += 1
            ref = grid_search(occ, s, g, True)
            rel.append(length(p) / length(ref))
    rate, ref = ok / len(envs), straight / len(envs)
    return "planning success", rate, ref, rate > ref and rate >= 0.8, \
        f"100 maps; path length / A* = {np.mean(rel):.3f}" if rel else "no path found"


def figure8(T, dt):
    t = np.arange(T) * dt
    w = 2 * np.pi / 15
    pos = np.stack([5 * np.sin(w * t), 5 * np.sin(w * t) * np.cos(w * t)], 1)
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    return pos, vel, acc


def run_integrator(model, closed=True):
    dt, T = 0.05, 600
    rng = np.random.default_rng(777)
    ref_p, ref_v, ref_a = figure8(T + 25, dt)
    A = np.block([[np.eye(2), dt * np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
    B = np.vstack([0.5 * dt ** 2 * np.eye(2), dt * np.eye(2)])
    x = np.concatenate([ref_p[0] + [1.0, 0.0], ref_v[0]])
    dist = np.array([0.4, -0.3])
    Q, Rm = np.diag([10, 10, 1, 1]), 0.1 * np.eye(2)
    if model == "lqr":
        from scipy.linalg import solve_discrete_are
        P = solve_discrete_are(A, B, Q, Rm)
        K = np.linalg.solve(Rm + B.T @ P @ B, B.T @ P @ A)
    integ, err = np.zeros(2), []
    for k in range(T):
        e = x - np.concatenate([ref_p[k], ref_v[k]])
        u = ref_a[k].copy()
        if closed and model == "pid":
            integ += e[:2] * dt
            u += -6.0 * e[:2] - 4.0 * e[2:] - 2.0 * integ
        elif closed and model == "lqr":
            u += -K @ e
        elif closed and model == "mpc":
            N = 20
            Phi = np.vstack([np.linalg.matrix_power(A, i + 1) for i in range(N)])
            G = np.zeros((4 * N, 2 * N))
            for i in range(N):
                for j in range(i + 1):
                    G[4 * i:4 * i + 4, 2 * j:2 * j + 2] = np.linalg.matrix_power(A, i - j) @ B
            Qb, Rb = np.kron(np.eye(N), Q), np.kron(np.eye(N), Rm)
            refs = np.concatenate([np.concatenate([ref_p[k + i + 1], ref_v[k + i + 1]]) for i in range(N)])
            ff = np.concatenate([ref_a[k + i] for i in range(N)])
            free = Phi @ x + G @ ff - refs
            du = -np.linalg.solve(G.T @ Qb @ G + Rb, G.T @ Qb @ free)
            u = ff[:2] + du[:2]
        u = np.clip(u, -8, 8)
        x = A @ x + B @ (u + dist + rng.normal(0, 0.2, 2))
        err.append(np.linalg.norm(x[:2] - ref_p[k + 1]))
    return float(np.sqrt(np.mean(np.square(err))))


def run_bicycle(model, closed=True):
    dt, T, L, v = 0.05, 800, 2.7, 5.0
    rng = np.random.default_rng(777)
    xs = np.linspace(0, 250, 5001)
    road = np.stack([xs, 3 * np.sin(xs / 15)], 1)
    hd = np.arctan2(np.gradient(road[:, 1]), np.gradient(road[:, 0]))
    curv = np.gradient(hd) / np.linalg.norm(np.gradient(road, axis=0), axis=1)
    x, y, th = 0.0, 1.0, hd[0]
    err = []
    for _ in range(T):
        i = int(np.argmin((road[:, 0] - x) ** 2 + (road[:, 1] - y) ** 2))
        ff = np.arctan(L * curv[i])
        if not closed:
            delta = ff
        elif model == "purepursuit":
            ld = 2.0 + 0.5 * v
            j = min(i + int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(road[i:], axis=0), axis=1)), ld)),
                    len(road) - 1)
            alpha = np.arctan2(road[j, 1] - y, road[j, 0] - x) - th
            delta = np.arctan2(2 * L * np.sin(alpha), ld)
        else:                                                                       # stanley (front axle)
            fx, fy = x + L * np.cos(th), y + L * np.sin(th)
            k = int(np.argmin((road[:, 0] - fx) ** 2 + (road[:, 1] - fy) ** 2))
            e = np.sin(hd[k]) * (fx - road[k, 0]) - np.cos(hd[k]) * (fy - road[k, 1])
            delta = (hd[k] - th + np.pi) % (2 * np.pi) - np.pi + np.arctan2(1.5 * e, v)
        delta = np.clip(delta + 0.02, -0.6, 0.6)                              # 0.02 rad steering bias
        x += v * np.cos(th) * dt
        y += v * np.sin(th) * dt
        th += v / L * np.tan(delta) * dt + rng.normal(0, 0.002)
        err.append(np.sqrt(((road[:, 0] - x) ** 2 + (road[:, 1] - y) ** 2).min()))
    return float(np.sqrt(np.mean(np.square(err))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=PLANNERS + CONTROLLERS)
    a = ap.parse_args()
    seed_all()
    group = "PLAN" if a.model in PLANNERS else "CTRL"
    run = Run(f"{'cplan' if group == 'PLAN' else 'ctrl'}_{a.model}", group, "S-run", 60)
    if group == "PLAN":
        metric, v, ref, ok, notes = run_planner(a.model)
    else:
        f = run_integrator if a.model in ("pid", "lqr", "mpc") else run_bicycle
        v, ref = f(a.model), f(a.model, closed=False)
        metric, ok = "RMS tracking error (m)", v < ref
        notes = ("2D double integrator, figure-8, 1 m initial offset, constant disturbance + noise"
                 if f is run_integrator else "kinematic bicycle, sine road, 1 m offset, 0.02 rad steering bias")
    run.finish("pass" if ok else "fail", "works, better than the reference" if ok else "not better than the reference",
               metric, v, ref, notes)


if __name__ == "__main__":
    main()
