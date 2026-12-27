#!/usr/bin/env python3
r"""
Landau-Lifshitz equation S_t = S x S_xx on an ordinary CPU
==========================================================

Classical counterpart of ll_ist_quantum.py: same equation, initial states, times, output
points and plots, but no quantum circuits. Needs numpy, scipy and matplotlib only (keep
ll_ist_quantum.py in the same folder; its classical functions are reused).

Two independent methods, compared with each other and, for pure solitons, with the exact formula:

  ist   Inverse scattering transform, the same three steps as the quantum version:
          scattering data r(lambda), {lambda_j, b_j}     products of 2x2 matrices  (circuits A, B)
          evolution r e^{-4i lambda^2 t}, b_j e^{-4i lambda_j^2 t}   a multiplication (circuit A)
          GLM equation (1 + iH) X = B for every x        dense linear solve        (circuit C)
        The cost does not depend on t.
  pde   Direct integration: 4th-order finite differences in x, Runge-Kutta 4 in time.
        The cost grows with t. Works on the periodic box [-W, W] (--pde-half-width).

Many solitons: the individual lambda_j become extremely sensitive to the slicing (8 solitons:
errors of 0.04 even with 9600 slices) although S(x,t) itself is accurate to about 5e-4.

Examples
  python ll_classical.py                                      # one soliton, both methods
  python ll_classical.py --case n_soliton --solitons 8 --times 0 0.1
  python ll_classical.py --case two_soliton --frames 21 --t-max 1       # GIFs, sphere plots
  python ll_classical.py --case two_soliton --compare results/two_soliton.npz
         # difference to a stored quantum run, at that run's times and points
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import newton

import ll_ist_quantum as ll


def scattering_data(S0, L, slices, lam):
    """a, b on the real grid lam and lambda_j, b_j, a'(lambda_j) of the bound states."""
    coarse = max(480, slices // 4)
    dx = 2 * L / coarse
    guess = ll.find_bound_states(S0(-L + dx * (np.arange(coarse) + 0.5)), dx, L)
    dx = 2 * L / slices
    S = S0(-L + dx * (np.arange(slices) + 0.5))
    M = np.einsum("ip,pab->iab", S, ll.PAULI)
    v = np.zeros((len(lam), 2), complex)
    v[:, 0] = 1
    c, s = np.cos(lam * dx)[:, None], -1j * np.sin(lam * dx)[:, None]
    for m in M:
        v = c * v + s * (v @ m.T)
    a, b = v[:, 0] * np.exp(2j * lam * L), v[:, 1]

    def a_at(l):
        return ll.a_of_lambda(S, l, dx, L)
    lams, bj, da, h = [], [], [], 1e-4
    for l in guess:
        l = complex(newton(a_at, l, tol=1e-12, maxiter=60))
        steps, cut = ll.slices(S, l, dx), ll.meeting_point(S, l, dx)
        phi, psi = np.array([1, 0j]), np.array([0j, 1])
        for m in steps[:cut]:
            phi = m @ phi
        for m in steps[cut:][::-1]:
            psi = np.linalg.solve(m, psi)
        lams.append(l)
        bj.append(np.vdot(psi, phi) / np.vdot(psi, psi))
        da.append((a_at(l + h) - a_at(l - h)) / (2 * h))
    return a, b, np.array(lams, complex), np.array(bj, complex), np.array(da, complex)


def solve_ist(S0, xs, times, args):
    """S(x,t), shape (time, x, 3), by the classical inverse scattering transform."""
    n = 2 ** args.n_lambda
    dlam = 2 * args.lambda_max / n
    lam = -args.lambda_max + dlam * (np.arange(n) + 0.5)
    a, b, lams, bj, da = scattering_data(S0, args.L, args.slices, lam)
    for l, v in zip(lams, bj):
        print(f"    lambda = {l:.5f}   b = {v:.5f}")
    print(f"    {len(lams)} soliton(s), max |r| = {np.abs(b / a).max():.2e}")
    node, w = np.polynomial.legendre.leggauss(args.nodes)
    y, wy = args.y_max * (node + 1) / 2, args.y_max * w / 2
    sw, zero, one = np.sqrt(wy), np.zeros((len(y), len(y))), np.eye(2 * len(y))

    def spin(kernels, waves, x):
        """Solve the GLM system at x, from the side on which the kernel is smaller."""
        best = None
        for K, E, pos in zip(kernels, waves, (x, -x)):
            # F(2x + y + z) = sum_k c_k e^{2i lam_k x} e^{i lam_k y} e^{i lam_k z}: a matrix product
            c = np.append(K.r, K.c) * np.exp(2j * pos * np.append(K.lam, K.lj))
            F = (E * c) @ E.T
            if best is None or np.linalg.norm(F) < np.linalg.norm(best[0]):
                best = F, np.conj(E @ c)
        F, rhs = best
        X = np.linalg.solve(one + np.block([[zero, -F.conj().T], [F, zero]]),
                            np.append(rhs, 0 * rhs))
        u, wc = sw @ X[:len(y)], 1 + sw @ X[len(y):]        # spinor (u, w*)
        p = 2 * np.conj(u) * wc
        S = np.array([p.real, p.imag, abs(wc) ** 2 - abs(u) ** 2])
        return S / np.linalg.norm(S)
    out = []
    for t in times:
        bt, bjt = b * np.exp(-4j * lam ** 2 * t), bj * np.exp(-4j * lams ** 2 * t)
        K = ll.Kernel(lam, bt / a, lams, bjt, da)
        K.r_mirror = -bt / np.conj(a) * dlam / (2 * np.pi)          # data of S(-x)
        K.c_mirror = -1j * (1 / np.conj(bjt)) / np.conj(da)
        kernels = K, K.mirrored()
        waves = [sw[:, None] * np.exp(1j * np.outer(y, np.append(k.lam, k.lj))) for k in kernels]
        out.append([spin(kernels, waves, x) for x in xs])
    return np.array(out)


def solve_pde(S0, xs, times, args):
    xr, fields = ll.pde_reference(S0, times, args.pde_half_width, args.pde_points)
    edge = max(np.abs(F[[0, -1], :2]).max() for F in fields)
    if edge > 1e-3:
        print("    WARNING: the solution reaches the edge of the periodic box; raise --pde-half-width")
    return np.array([CubicSpline(xr, F)(xs) for F in fields]), (xr, fields)


def rms(A, B):
    return np.sqrt(np.mean((A - B) ** 2, axis=(1, 2)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Landau-Lifshitz equation on a CPU, without quantum circuits")
    p.add_argument("--method", choices=["ist", "pde", "both"], default="both")
    p.add_argument("--case", choices=["soliton", "two_soliton", "n_soliton", "pulse"], default="soliton")
    p.add_argument("--solitons", type=int, default=3, help="number of solitons for --case n_soliton")
    p.add_argument("--times", type=float, nargs="+", help="increasing, >= 0")
    p.add_argument("--frames", type=int, help="evenly spaced times from 0 to t-max, with GIFs")
    p.add_argument("--t-max", type=float)
    p.add_argument("--nx", type=int, default=41, help="number of output points x")
    p.add_argument("--x-max", type=float, default=5.0)
    p.add_argument("--L", type=float, default=12.0, help="ist: scattering domain [-L, L]")
    p.add_argument("--slices", type=int, help="ist: x slices; default 2400, n_soliton: 1200 per soliton")
    p.add_argument("--n-lambda", type=int, default=9, help="ist: 2^n spectral points")
    p.add_argument("--lambda-max", type=float, default=8.0)
    p.add_argument("--nodes", type=int, default=96, help="ist: GLM quadrature nodes")
    p.add_argument("--y-max", type=float, default=30.0, help="ist: GLM integration window")
    p.add_argument("--pde-half-width", type=float, default=24.0)
    p.add_argument("--pde-points", type=int, help="default: adapted to the steepness, at least 960")
    p.add_argument("--compare", help=".npz file written by ll_ist_quantum.py")
    p.add_argument("--sphere-x", type=float, nargs="+", default=[-2, -1, 0, 1, 2])
    p.add_argument("--frame-ms", type=int, default=250)
    p.add_argument("--output", default="ll_classical_result")
    a = p.parse_args(argv)
    if a.compare and (a.times or a.frames):
        p.error("--compare takes the times from the file; drop --times / --frames")
    if a.t_max is not None and a.frames is None:
        p.error("--t-max needs --frames")
    many = a.case == "n_soliton"
    a.slices = a.slices or max(2400, 1200 * a.solitons if many else 0)
    if a.frames is not None:
        if a.times or a.frames < 2:
            p.error("use --frames (>= 2) without --times")
        t_max = a.t_max if a.t_max is not None else 0.1 if many else 0.5 if a.case == "pulse" else 1.0
        if t_max <= 0:
            p.error("--t-max must be > 0")
        a.times = [float(t) for t in np.linspace(0, t_max, a.frames)]
    a.times = a.times or ([0.0, 0.05, 0.1] if many else [0.0, 0.5, 1.0])
    if a.times != sorted(a.times) or a.times[0] < 0:
        p.error("--times must be increasing and >= 0")
    return a


def main():
    args = parse_args()
    xs, quantum = np.linspace(-args.x_max, args.x_max, args.nx), None
    if args.compare:
        with np.load(args.compare) as d:
            xs, args.times, quantum = d["x"], [float(t) for t in d["t"]], d["S"]
    S0, S, reference = ll.initial_field(args.case, args.solitons), {}, None
    if args.method in ("ist", "both"):
        print("[ist] classical inverse scattering transform")
        start = time.perf_counter()
        S["ist"] = solve_ist(S0, xs, args.times, args)
        print(f"    {time.perf_counter() - start:.2f} s")
    if args.method in ("pde", "both"):
        print("[pde] direct integration")
        start = time.perf_counter()
        S["pde"], reference = solve_pde(S0, xs, args.times, args)
        print(f"    {time.perf_counter() - start:.2f} s")

    columns = {}
    if ll.soliton_data(args.case, args.solitons):
        exact = np.array([ll.exact_field(args.case, args.solitons, xs, t) for t in args.times])
        for k, v in S.items():
            columns[f"{k} vs exact"] = rms(v, exact)
        if quantum is not None:
            columns["quantum vs exact"] = rms(quantum, exact)
    if len(S) == 2:
        columns["ist vs pde"] = rms(S["ist"], S["pde"])
    if quantum is not None:
        for k, v in S.items():
            columns[f"quantum vs {k}"] = rms(quantum, v)
    if columns:
        print("\nRMS difference per spin component\n      t" + "".join(f"{c:>18s}" for c in columns))
        for i, t in enumerate(args.times):
            print(f"  {t:5.2f}" + "".join(f"{v[i]:18.2e}" for v in columns.values()))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output + ".npz", x=xs, t=args.times, **{f"S_{k}": v for k, v in S.items()})
    main_result = S.get("ist", S.get("pde"))
    args.method_label = "classical IST" if "ist" in S else "PDE at the output points"
    results = [dict(t=t, S=v) for t, v in zip(args.times, main_result)]
    if reference is None:       # the plots always show the direct solution as a line
        reference = ll.pde_reference(S0, args.times, args.pde_half_width, args.pde_points)
    ll.plot(xs, results, reference, args)
    print(f"\nSaved {args.output}.npz and {args.output}.png")
    if args.frames:
        ll.plot_frames(xs, results, reference, args)
        ll.plot_sphere(xs, results, args)


if __name__ == "__main__":
    main()
