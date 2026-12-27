#!/usr/bin/env python3
r"""
Bethe ansatz for the spin-1/2 Heisenberg ferromagnet on a CPU
=============================================================

Model: periodic chain of N quantum spins,

        H = -J sum_j ( S_j . S_{j+1} - 1/4 ) ,      ground state = all spins up, E = 0.

This is the QUANTUM magnet whose classical limit (large spin, long waves) is the
Landau-Lifshitz equation of ll_classical.py / ll_ist_quantum.py / ll_rh_quantum.py.

Eigenstates with M flipped spins (magnons) are given by M rapidities u_j that solve

   ((u_j + i/2)/(u_j - i/2))^N = prod_{l != j} (u_j - u_l + i)/(u_j - u_l - i)     (Bethe equations)
   momentum  e^{i k_j} = (u_j + i/2)/(u_j - i/2) ,     E = J sum_j (1/2)/(u_j^2 + 1/4).

  scattering states   all u_j real: magnons that pass through each other
  bound states        u_j = u + i (M + 1 - 2j)/2 (a "string"): magnons that travel together.
                      These are the quantum version of the Landau-Lifshitz solitons.

LINK TO THE SOLITONS (derived here from the conserved quantities, unit lattice constant)
  A Landau-Lifshitz soliton with eigenvalue lambda = xi + i eta contains (1/2) int (1 - S_z) dx
  = eta/|lambda|^2 magnons and has energy (J/4)(1/2) int |S_x|^2 dx = 2 J eta. With
        lambda = 1/(2u - iM)
  this gives exactly M magnons and exactly the energy of the infinite-chain Bethe string,
  E = 2 J M/(4u^2 + M^2) = (J/M)(1 - cos K).

The script solves the Bethe equations, builds the wave function (coordinate Bethe ansatz), and
checks it against H and against exact diagonalisation of the M-magnon sector.

EXAMPLES (numpy, scipy, matplotlib)
  python bethe_classical.py                                     # bound state of 2 magnons, N = 8
  python bethe_classical.py --kind scattering --quantum-numbers -0.5 1.5
  python bethe_classical.py --sites 12 --magnons 3 --momentum 5
  python bethe_classical.py --sites 16 --spectrum               # all 2-magnon states
"""
import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.optimize import fsolve, root


# ============================================================================
# Bethe equations
# ============================================================================
def energy(u, J=1.0):
    return float(np.real(J * np.sum(0.5 / (np.asarray(u, complex) ** 2 + 0.25))))


def momentum(u):
    u = np.asarray(u, complex)
    return float(np.angle(np.prod((u + 0.5j) / (u - 0.5j))) % (2 * np.pi))


def bethe_residual(u, N):
    """Largest violation of the Bethe equations (difference of both sides, relative)."""
    u, worst = np.asarray(u, complex), 0.0
    for j in range(len(u)):
        d = u[j] - np.delete(u, j)
        left = (u[j] + 0.5j) ** N * np.prod(d - 1j)
        right = (u[j] - 0.5j) ** N * np.prod(d + 1j)
        worst = max(worst, abs(left - right) / (abs(left) + abs(right)))
    return worst


def allowed_quantum_numbers(N, M):
    top = (N - M - 1) / 2
    return np.arange(-top, top + 0.5)


def solve_scattering(N, numbers):
    """Real rapidities from the logarithmic Bethe equations with quantum numbers I_j."""
    I = np.array(sorted(numbers), float)
    allowed = allowed_quantum_numbers(N, len(I))
    if len(set(I)) != len(I) or not all(np.isclose(allowed, i).any() for i in I):
        raise ValueError(f"quantum numbers must be different values from {allowed.tolist()}")

    def equations(u):
        return N * np.arctan(2 * u) - np.pi * I - np.arctan(u[:, None] - u[None, :]).sum(1)
    u, _, ok, message = fsolve(equations, 0.5 * np.tan(np.pi * I / N), full_output=True, xtol=1e-13)
    if ok != 1 and np.abs(equations(u)).max() > 1e-9:
        raise ValueError(f"no real solution for these quantum numbers: {message}")
    return u.astype(complex)


def solve_pair(N, m):
    """Two bound magnons u = x +- i (1/2 + d) with K = 2 pi m / N. The Bethe equations reduce to
    (1 + d)/d = (-1)^m e^{q N}, q = decay rate of the pair; solved by iteration from d = 0."""
    c, d = 1 / np.tan(np.pi * m / N), 0.0
    for _ in range(500):
        root_arg = c * c - 4 * d * (1 + d)
        if root_arg < 0:
            return None
        x = (c + np.sign(c) * np.sqrt(root_arg)) / 2            # keeps the total momentum at K
        ratio = abs((x + 1j * (1 + d)) / (x + 1j * d)) ** N
        new = 1 / ((-1) ** m * ratio - 1)
        if abs(new - d) <= 1e-15 * (abs(d) + 1e-3):
            return x + 1j * (0.5 + new) * np.array([1, -1])
        d = new
    return None


def solve_bound(N, M, m):
    """String solution with total momentum K = 2 pi m / N, including its finite-size deviation."""
    K = 2 * np.pi * m / N
    if M < 2:
        raise ValueError("a bound state needs at least 2 magnons")
    if not 0 < m < N:
        raise ValueError("--momentum must be between 1 and N - 1")
    center = M / 2 / np.tan(K / 2)
    if abs(center) < 1e-9 and M % 2 == 0:
        raise ValueError("K = pi is the singular string (u = +-i/2): choose another --momentum")
    ideal = center + 1j * (M + 1 - 2 * np.arange(1, M + 1)) / 2
    scale = np.abs(ideal).max() + 1

    def equations(v):
        u, out = v[:M] + 1j * v[M:], []
        for j in range(M):
            d = u[j] - np.delete(u, j)
            out.append((((u[j] + 0.5j) / scale) ** N * np.prod(d - 1j)
                        - ((u[j] - 0.5j) / scale) ** N * np.prod(d + 1j)))
        return np.append(np.real(out), np.imag(out))
    if M == 2:
        u = solve_pair(N, m)
        if u is not None and bethe_residual(u, N) < 1e-3:
            return u            # tiny d: the residual itself is dominated by rounding of d
    best, rng = None, np.random.default_rng(0)
    for trial in range(400):
        # the string is stretched or squeezed by an amount that is exponentially small in N
        size = 10 ** rng.uniform(-9, -0.3)
        stretch = 1 + rng.choice([-1, 1]) * size
        start = center + (ideal - center) * stretch + (rng.normal(size=M) * size * 0.3 if M > 2 else 0)
        sol = root(equations, np.append(start.real, start.imag), method="hybr", options=dict(xtol=1e-14))
        u = sol.x[:M] + 1j * sol.x[M:]
        gaps = [abs(a - b) for a, b in combinations(u, 2)]
        if min(gaps) < 1e-3 or np.abs(u.imag).max() < 0.3 or bethe_residual(u, N) > 1e-8:
            continue
        if abs(np.exp(1j * (momentum(u) - K)) - 1) > 1e-6 or abs(np.sum(u.imag)) > 1e-6:
            continue
        distance = np.abs(np.sort_complex(u) - np.sort_complex(ideal)).max()
        if best is None or distance < best[0] - 1e-9:
            best = distance, u
        if trial > 60:
            break
    if best is None:
        raise ValueError(f"no bound state of {M} magnons found at momentum 2 pi {m}/{N} "
                         "(for small |K| it does not exist on a finite ring; for long strings the solver may fail)")
    return best[1][np.argsort(-best[1].imag)]


# ============================================================================
# Wave function and Hamiltonian in the M-magnon sector
# ============================================================================
def sector(N, M):
    return list(combinations(range(N), M))


def wave_function(u, N):
    """Coordinate Bethe ansatz: psi(x_1 < ... < x_M) = sum_P A_P exp(i sum_j k_{P j} x_j)."""
    u, M = np.asarray(u, complex), len(u)
    z = (u + 0.5j) / (u - 0.5j)
    x = np.array(sector(N, M))
    psi = np.zeros(len(x), complex)
    for P in permutations(range(M)):
        A = np.prod([1 + 1j / (u[P[a]] - u[P[b]]) for a in range(M) for b in range(a + 1, M)])
        psi += A * np.prod(z[list(P)] ** x, axis=1)
    return psi / np.linalg.norm(psi)


def hamiltonian(N, M, J=1.0):
    states = sector(N, M)
    index = {s: i for i, s in enumerate(states)}
    H = np.zeros((len(states),) * 2)
    for i, s in enumerate(states):
        for j in range(N):
            a, b = j, (j + 1) % N
            if (a in s) != (b in s):        # antiparallel bond: -J (S.S - 1/4) = J/2 (1 - swap)
                H[i, i] += J / 2
                swapped = tuple(sorted(({a, b} - set(s)) | (set(s) - {a, b})))
                H[index[swapped], i] -= J / 2
    return H


def full_vector(psi, N, M):
    """Amplitudes in the 2^N basis; site 0 = most significant bit, 1 = flipped spin."""
    v = np.zeros(2 ** N, complex)
    for s, a in zip(sector(N, M), psi):
        v[sum(1 << (N - 1 - x) for x in s)] = a
    return v


def cluster_probability(prob, N, M):
    """Probability that all flipped spins fit into a window of length w = M .. N on the ring."""
    out = np.zeros(N + 1)
    for s, p in zip(sector(N, M), prob):
        gaps = np.diff(np.append(s, s[0] + N))
        out[N - gaps.max() + 1] += p
    return out[M:]


# ============================================================================
# Command line
# ============================================================================
def add_state_options(p):
    p.add_argument("--sites", type=int, default=8, help="number of spins N")
    p.add_argument("--magnons", type=int, default=2, help="number of flipped spins M")
    p.add_argument("--kind", choices=["bound", "scattering"], default="bound")
    p.add_argument("--momentum", type=int, help="bound: K = 2 pi m / N; default m = N/2 - 1")
    p.add_argument("--quantum-numbers", type=float, nargs="+", help="scattering: M different I_j")
    p.add_argument("--J", type=float, default=1.0)


def solve_state(a, p):
    N, M = a.sites, a.magnons
    if not 1 <= M <= N // 2:
        p.error("--magnons must be between 1 and N/2")
    if M == 1:
        a.kind = "scattering"
    try:
        if a.kind == "bound":
            a.momentum = a.momentum if a.momentum is not None else N // 2 - 1
            return solve_bound(N, M, a.momentum)
        if a.quantum_numbers is None:
            I = allowed_quantum_numbers(N, M)
            a.quantum_numbers = [float(v) for v in I[len(I) // 2:][::2][:M]] if M == 1 else \
                [float(v) for v in I[np.linspace(1, len(I) - 1, M).astype(int)]]
        if len(a.quantum_numbers) != M:
            p.error(f"--quantum-numbers needs {M} values")
        return solve_scattering(N, a.quantum_numbers)
    except ValueError as e:
        p.error(str(e))


def describe(u, a):
    print(f"N = {a.sites} spins, M = {a.magnons} magnon(s), {a.kind} state")
    print("  rapidities u =", "  ".join(f"{v:.6f}" for v in u))
    print(f"  Bethe equations violated by {bethe_residual(u, a.sites):.1e}")
    print(f"  total momentum K = {momentum(u) / np.pi:.4f} pi,   Bethe energy E = {energy(u, a.J):.8f}")


def plot_spectrum(N, J, output):
    """All 2-magnon levels: exact diagonalisation against the complete set of Bethe solutions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H, states = hamiltonian(N, 2, J), sector(N, 2)
    index = {s: i for i, s in enumerate(states)}
    shift = np.zeros_like(H)
    for i, s in enumerate(states):
        shift[index[tuple(sorted((x + 1) % N for x in s))], i] = 1
    # H and the translation commute: diagonalise H + small multiple of a function of the shift
    exact = []
    for m in range(N):
        P = sum(np.exp(2j * np.pi * m * r / N) * np.linalg.matrix_power(shift, r) for r in range(N)) / N
        w, V = np.linalg.eigh(P)
        V = V[:, w > 0.5]
        exact += [(m, e) for e in np.linalg.eigvalsh(V.conj().T @ H @ V)]
    scattering = [solve_scattering(N, I) for I in combinations(allowed_quantum_numbers(N, 2), 2)]
    points = {"scattering states": [(momentum(u) * N / (2 * np.pi), energy(u, J)) for u in scattering]}
    bound = []
    for m in range(2, N - 1):
        if 2 * m == N:
            bound.append((m, J))                        # singular string, known exactly: E = J
        else:
            bound.append((m, energy(solve_bound(N, 2, m), J)))
    points["bound states (strings)"] = bound
    points["descendants of 0 or 1 magnon"] = [(m, J * (1 - np.cos(2 * np.pi * m / N))) for m in range(N)]
    bethe = np.array(sorted((round(k) % N, e) for v in points.values() for k, e in v))
    exact = np.array(sorted(exact))
    worst = max(np.abs(np.sort(bethe[bethe[:, 0] == m, 1]) - np.sort(exact[exact[:, 0] == m, 1])).max()
                for m in range(N))
    print(f"  {len(exact)} exact levels, {len(bethe)} Bethe levels, largest difference {worst:.1e}")
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    ax.plot(exact[:, 0] * 2 / N, exact[:, 1], "_", color="0.55", ms=14, mew=2, label="exact diagonalisation")
    for (name, v), c, mk in zip(points.items(), ["#0072b2", "#d55e00", "#009e73"], "o^s"):
        v = np.array(v)
        ax.plot(np.round(v[:, 0]) % N * 2 / N, v[:, 1], mk, color=c, ms=5, mfc="none", label="Bethe: " + name)
    K = np.linspace(0, 2 * np.pi, 200)
    ax.plot(K / np.pi, J / 2 * (1 - np.cos(K)), color="#d55e00", lw=1,
            label="infinite chain string = Landau-Lifshitz soliton")
    ax.set(xlabel="total momentum K / $\\pi$", ylabel="energy E", title=f"All states with 2 flipped spins, N = {N}")
    ax.set_ylim(-0.1 * J, 5.9 * J)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    fig.savefig(output + "_spectrum.png", dpi=150)
    print(f"Saved {output}_spectrum.png")


def main():
    p = argparse.ArgumentParser(description="Bethe ansatz for the Heisenberg ferromagnet on a CPU")
    add_state_options(p)
    p.add_argument("--spectrum", action="store_true", help="compare all 2-magnon states with exact diagonalisation")
    p.add_argument("--output", default="bethe_classical")
    a = p.parse_args()
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    if a.spectrum:
        if not 5 <= a.sites <= 21:
            p.error("--spectrum needs 5 <= --sites <= 21 (some strings become real beyond that)")
        return plot_spectrum(a.sites, a.J, a.output)
    N, M = a.sites, a.magnons
    u = solve_state(a, p)
    describe(u, a)
    psi, H = wave_function(u, N), hamiltonian(N, M, a.J)
    levels = np.linalg.eigvalsh(H)
    print(f"  |H psi - E psi| = {np.linalg.norm(H @ psi - energy(u, a.J) * psi):.1e}"
          f",   nearest exact level differs by {np.abs(levels - energy(u, a.J)).min():.1e}")
    if a.kind == "bound":
        K = momentum(u)
        center = M / 2 / np.tan(K / 2)
        lam = 1 / (2 * center - 1j * M)
        print(f"  infinite chain: string energy (J/M)(1 - cos K) = {a.J / M * (1 - np.cos(K)):.8f}")
        print(f"  corresponding Landau-Lifshitz soliton: lambda = {lam:.5f}, magnons "
              f"{lam.imag / abs(lam) ** 2:.4f}, energy {2 * a.J * lam.imag:.8f}")
    w = cluster_probability(np.abs(psi) ** 2, N, M)
    print("  probability that all flipped spins lie within w neighbouring sites:")
    print("    " + "  ".join(f"w={i + M}: {v:.3f}" for i, v in enumerate(w) if v > 1e-12))
    np.savez(a.output + ".npz", u=u, energy=energy(u, a.J), psi=full_vector(psi, N, M) if N <= 20 else psi, cluster=w)
    print(f"Saved {a.output}.npz")


if __name__ == "__main__":
    main()
