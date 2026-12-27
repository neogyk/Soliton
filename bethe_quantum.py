#!/usr/bin/env python3
r"""
Bethe ansatz for the spin-1/2 Heisenberg ferromagnet on qubits (PennyLane)
==========================================================================

Quantum counterpart of bethe_classical.py (keep both files, and ll_ist_quantum.py for the gate
compiler, in one folder). Each qubit IS one spin of the chain: |0> = up, |1> = flipped.

        H = -J sum_j ( S_j . S_{j+1} - 1/4 ),     N spins on a ring, M flipped spins (magnons)

This is the quantum inverse scattering method. Do not confuse it with ll_ist_quantum.py, which
solves the CLASSICAL Landau-Lifshitz equation with quantum circuits.

WHAT THE PROGRAM DOES
  1. Solves the Bethe equations for the rapidities u_j on the CPU (a small set of equations).
  2. Compiles them into a circuit that prepares the Bethe eigenstate on N qubits.
  3. Measures on the state: energy (all qubits in the Z, X and Y basis) and how close the flipped
     spins stay together, which distinguishes bound states (quantum solitons) from scattering.
  4. Eigenstate test without any reference data: prepare, evolve with e^{-iHt} (Trotter), undo the
     preparation. An eigenstate returns to |0...0> with probability 1 at every time.

WHY THIS CIRCUIT ("algebraic Bethe circuit", Sopena et al., Quantum 6, 796 (2022))
  * In the algebraic Bethe ansatz the state is B(u_1) ... B(u_M)|0...0>, where B is an entry of
    the monodromy matrix, a product of Lax operators L = (u - i/2) + i * swap along the chain.
    Each B carries one auxiliary spin past all sites. M of them form a matrix product state (MPS)
    with bond dimension 2^M.
  * The Lax operators are not unitary, so applying them directly needs post-selection whose success
    probability can fall exponentially. Bringing the MPS to canonical form (QR/SVD on matrices of
    size 2^M, linear in N) turns them into unitaries on M + 1 neighbouring qubits.
  * Result: a staircase of N - M gates. Deterministic, no ancillas, depth linear in N, and valid
    for complex rapidities (bound states) as well as for real ones.
  * Limit: gates on M + 1 qubits cost about 4^M CNOTs, so this is for few magnons, long chains.
    A CPU handles that regime too: this is a demonstration, not a quantum speed-up.

EXAMPLES
  python bethe_quantum.py                                        # bound pair, N = 8
  python bethe_quantum.py --kind scattering
  python bethe_quantum.py --sites 10 --magnons 3 --momentum 4 --shots 20000
"""
import argparse
from pathlib import Path

import numpy as np
import pennylane as qml

import bethe_classical as bc
import ll_ist_quantum as ll


# ============================================================================
# Algebraic Bethe ansatz -> matrix product state -> staircase of unitaries
# ============================================================================
def lax_tensor(u):
    """All M Lax operators at one site acting on spin up: array [left bond, spin, right bond]."""
    M = len(u)
    out = np.zeros((2 ** M, 2, 2 ** M), complex)
    for a_in in range(2 ** M):
        state = np.zeros((2,) * (M + 1), complex)       # auxiliary spins 0..M-1, chain spin
        state[tuple(int(b) for b in format(a_in, f"0{M}b")) + (0,)] = 1
        for m, v in enumerate(u):
            swapped = np.swapaxes(state, m, M)
            state = ((v - 0.5j) * state + 1j * swapped) / (v + 0.5j)
        out[a_in] = state.reshape(2 ** M, 2).T
    return out


def bethe_mps(u, N):
    """Right-canonical MPS of B(u_1)...B(u_M)|0...0>. The auxiliary spins enter flipped and leave
    up, so exactly M flipped spins are deposited in the chain. They travel from the last site to
    the first; the other direction gives the mirror image, with momentum -K and the same energy."""
    M, A = len(u), lax_tensor(u).transpose(2, 1, 0)
    tensors = [A] * N
    tensors[0], tensors[-1] = A[:1], A[:, :, -1:]
    for j in range(N - 1):                              # left to right: remove redundant bonds
        l, _, r = tensors[j].shape
        U, s, V = np.linalg.svd(tensors[j].reshape(2 * l, r), full_matrices=False)
        keep = s > 1e-13 * s[0]
        tensors[j] = U[:, keep].reshape(l, 2, -1)
        carry = s[keep, None] * V[keep]
        tensors[j + 1] = np.einsum("ab,bsc->asc", carry / np.linalg.norm(carry), tensors[j + 1])
    for j in range(N - 1, 0, -1):                       # right to left: canonical form
        l, _, r = tensors[j].shape
        U, s, V = np.linalg.svd(tensors[j].reshape(l, 2 * r), full_matrices=False)
        keep = s > 1e-12 * s[0]
        tensors[j] = V[keep].reshape(-1, 2, r)
        carry = U[:, keep] * s[keep]
        tensors[j - 1] = np.einsum("asb,bc->asc", tensors[j - 1], carry / np.linalg.norm(carry))
    tensors[0] = tensors[0] / np.linalg.norm(tensors[0])
    return tensors


def complete(columns, dim):
    """Unitary whose columns {index: vector} are given; the others are filled in."""
    index = sorted(columns)
    given = np.array([columns[i] for i in index]).T
    U = np.zeros((dim, dim), complex)
    U[:, index] = given
    left, _, _ = np.linalg.svd(given, full_matrices=True)
    U[:, [i for i in range(dim) if i not in columns]] = left[:, len(index):]
    return U


def staircase(tensors, M):
    """Gates U_j on qubits j..j+M. Before U_j the bond index sits on qubits j..j+M-1 and qubit
    j+M is |0>; afterwards qubit j holds spin j and qubits j+1..j+M hold the next bond index."""
    N, gates = len(tensors), []
    for j in range(N - M):
        l, _, r = tensors[j].shape
        cols = {}
        for a in range(l):
            v = np.zeros((2, 2 ** M), complex)
            v[:, :r] = tensors[j][a]
            cols[2 * a] = v.ravel()
        gates.append((complete(cols, 2 ** (M + 1)), list(range(j, j + M + 1))))
    rest = np.eye(tensors[N - M].shape[0], dtype=complex)[:, None, :]       # last M spins together
    for A in tensors[N - M:]:
        rest = np.einsum("axb,bsc->axsc", rest, A).reshape(rest.shape[0], -1, A.shape[2])
    W = complete({a: rest[a, :, 0] for a in range(len(rest))}, 2 ** M)
    gates[-1] = (np.kron(np.eye(2), W) @ gates[-1][0], gates[-1][1])
    return [qml.QubitUnitary(U, wires) for U, wires in gates]


# ============================================================================
# Measurements
# ============================================================================
def trotter(N, J, t, steps):
    """Second-order Trotter circuit for e^{-iHt}, up to a global phase."""
    groups = [[(j, (j + 1) % N) for j in range(start, N - N % 2, 2)] for start in (0, 1)]
    if N % 2:
        groups.append([(N - 1, 0)])                     # odd ring: the closing bond stands alone
    def layer(bonds, dt):
        return [g(-J * dt / 2, b) for b in bonds for g in (qml.IsingXX, qml.IsingYY, qml.IsingZZ)]
    order = [(g, 0.5) for g in groups[:-1]] + [(groups[-1], 1.0)] + [(g, 0.5) for g in groups[-2::-1]]
    return [op for _ in range(steps) for g, w in order for op in layer(g, w * t / steps)]


class Device:
    def __init__(self, N, shots, seed):
        self.N, self.shots = N, shots
        self.dev = qml.device("lightning.qubit", wires=N, seed=seed)

    def probabilities(self, ops):
        tape = qml.tape.QuantumScript(ops, [qml.probs(wires=range(self.N))], shots=self.shots)
        return np.asarray(qml.execute([tape], self.dev)[0])

    def state(self, ops):
        return np.asarray(qml.execute([qml.tape.QuantumScript(ops, [qml.state()])], self.dev)[0])


def measure_energy(dev, prepare, J):
    """<H> = -(J/4) sum_bonds (<XX> + <YY> + <ZZ> - 1), and the outcomes in the Z basis."""
    N, total, z_outcomes = dev.N, 0.0, None
    bits = 1 - 2 * ((np.arange(2 ** N)[:, None] >> np.arange(N - 1, -1, -1)) & 1)
    bonds = (bits * np.roll(bits, -1, axis=1)).sum(1)
    for basis in "ZXY":
        turn = {"Z": [], "X": [qml.RY(-np.pi / 2, q) for q in range(N)],
                "Y": [qml.RX(np.pi / 2, q) for q in range(N)]}[basis]
        p = dev.probabilities(prepare + turn)
        total += p @ bonds
        if basis == "Z":
            z_outcomes = p
    return -J / 4 * (total - N), z_outcomes


def save_circuit(prepare, a, output):
    import matplotlib.pyplot as plt
    N = a.sites
    fig, ax = qml.drawer.tape_mpl(qml.tape.QuantumScript(prepare, [qml.probs(wires=range(N))]),
                                  wire_order=range(N), style="black_white")
    ax.set_title(f"Algebraic Bethe circuit: {len(prepare)} gates on {a.magnons + 1} qubits each, "
                 f"{a.kind} state of {a.magnons} magnon(s)\nqubit j = spin j of the chain", loc="left", fontsize=14)
    fig.savefig(output + "_circuit.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    if a.magnons > 3:
        return print("  gate list skipped: compiling 5-qubit gates takes minutes")
    gates = ll.lower(prepare)
    cnots = sum(g.name == "CNOT" for g in gates)
    depth = qml.tape.QuantumScript(gates).specs["resources"].depth
    text = ll.to_qasm(gates, N, 0, [f"Bethe eigenstate, N = {N}, M = {a.magnons}, {a.kind}", f"{cnots} CNOTs"])
    text = "\n".join(l for l in text.split("\n") if not l.startswith("// for <X>"))
    Path(output + "_circuit.qasm").write_text(text)
    print(f"  circuit: {N} qubits, {len(prepare)} staircase gates = {cnots} CNOTs, depth {depth}")


def main():
    p = argparse.ArgumentParser(description="Bethe ansatz eigenstates on qubits (PennyLane)")
    bc.add_state_options(p)
    p.add_argument("--shots", type=int, help="shots per circuit; default: exact expectation values")
    p.add_argument("--t-max", type=float, default=6.0, help="eigenstate test: longest time (units 1/J)")
    p.add_argument("--nt", type=int, default=13, help="eigenstate test: number of times")
    p.add_argument("--dt", type=float, default=0.1, help="largest Trotter step")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", default="bethe_quantum")
    a = p.parse_args()
    if a.sites > 16:
        p.error("--sites > 16 is too large for this state-vector simulation")
    N, M = a.sites, a.magnons
    u = bc.solve_state(a, p)
    bc.describe(u, a)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)

    prepare, dev = staircase(bethe_mps(u, N), M), Device(N, a.shots, a.seed)
    save_circuit(prepare, a, a.output)
    exact = bc.full_vector(bc.wave_function(u, N), N, M)
    fidelity = abs(np.vdot(exact, dev.state(prepare))) ** 2     # also tells K from -K, E does not
    if fidelity < 0.999:
        print("  WARNING: the circuit does not prepare the requested state")
    print(f"  fidelity with the classical wave function: 1 - {max(0.0, 1 - fidelity):.1e}   (simulator only)")

    E, pz = measure_energy(dev, prepare, a.J)
    print(f"  measured energy {E:.6f},   Bethe energy {bc.energy(u, a.J):.6f}"
          f"   ({a.shots or 'infinitely many'} shots)")
    flipped = np.array([bin(i).count("1") for i in range(2 ** N)])
    print(f"  probability of exactly {M} flipped spins: {pz[flipped == M].sum():.6f}")
    index = [sum(1 << (N - 1 - x) for x in s) for s in bc.sector(N, M)]
    measured = bc.cluster_probability(pz[index], N, M)
    theory = bc.cluster_probability(np.abs(exact[index]) ** 2, N, M)

    times = np.linspace(0, a.t_max, a.nt)
    simple = [qml.X(q) for q in range(M)]               # M neighbouring flipped spins
    returns = []
    for start in (prepare, simple):
        undo = [qml.adjoint(g) for g in start[::-1]]
        returns.append([dev.probabilities(start + trotter(N, a.J, t, max(1, int(np.ceil(t / a.dt)))) + undo)[0]
                        for t in times])
    print(f"  eigenstate test: lowest return probability {min(returns[0]):.5f}"
          f"   (simple flipped block: {min(returns[1]):.5f})")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    w = np.arange(M, N // 2 + 2) if M == 2 else np.arange(M, N + 1)[:np.flatnonzero(theory > 1e-12).max() + 1]
    ax[0].bar(w, theory[:len(w)], color="0.8", label="classical Bethe ansatz")
    ax[0].plot(w, measured[:len(w)], "o", color="#0072b2", label="quantum circuit")
    ax[0].set(xlabel="sites spanned by all flipped spins", ylabel="probability", xticks=w,
              title=f"{a.kind} state: E = {E:.4f} measured, {bc.energy(u, a.J):.4f} Bethe")
    ax[1].plot(times, returns[0], "o-", color="#0072b2", label="Bethe state")
    ax[1].plot(times, returns[1], "s--", color="#d55e00", label=f"{M} neighbouring flipped spins")
    ax[1].set(xlabel="time (1/J)", ylabel="return probability", ylim=(-0.03, 1.08), title="eigenstate test")
    for x in ax:
        x.legend(frameon=False)
    fig.suptitle(f"Heisenberg ferromagnet, N = {N} spins, M = {M} magnon(s), K = {bc.momentum(u) / np.pi:.3f} $\\pi$")
    fig.savefig(a.output + ".png", dpi=150)
    np.savez(a.output + ".npz", u=u, energy_measured=E, energy_bethe=bc.energy(u, a.J), cluster_measured=measured,
             cluster_bethe=theory, times=times, return_bethe=returns[0], return_simple=returns[1])
    print(f"Saved {a.output}.png, .npz and the circuit files")


if __name__ == "__main__":
    main()
