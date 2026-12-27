#!/usr/bin/env python3
r"""
Landau-Lifshitz equation on a quantum computer: Riemann-Hilbert (RH) pipeline
=============================================================================

Same equation, cases, options and plots as ll_ist_quantum.py (keep both files in one folder).
Steps 1 and 2 (scattering data and their evolution, circuits A and B) are the same. The
inverse step solves a Riemann-Hilbert problem in the spectral variable lambda instead of the
GLM integral equation in x:

  Find M(lambda), analytic off the real axis, M -> 1 at infinity, whose boundary values
  jump across the axis by a matrix built from
        rho(lambda; x, t) = r(lambda) e^{2i lambda x - 4i lambda^2 t} + soliton poles.
  M at lambda = 0 is the gauge matrix g(x,t), and  S.sigma = g^+ sigma_3 g.

With P+ and P- the projectors on functions analytic in the upper / lower half plane
(Cauchy projectors), the RH problem for the two components A, B of M reads
        A - P+ rho* B = P+ rho* ,      B + P- rho A = 0      <=>      (1 + iH) X = b ,
        H = Pi V Pi ,   V = multiplication by the jump,   Pi = diag(P+, P-).

Soliton poles: subtracting from rho a function analytic in the upper half plane only
redefines M there (a triangular factor), so rho may be replaced by its part analytic in the
lower half plane. For a soliton this is -c_j e^{2i lambda_j x}/(lambda - lambda_j): the poles
disappear from the problem and become part of the jump on the real axis.

WHY THIS CIRCUIT (circuit D, n + m + 2 qubits)
----------------------------------------------
  * lambda = s tan(pi j / 2^n) maps the real axis to the unit circle. There P+ and P- just
    select non-negative / negative Fourier modes. So the Cauchy projector, a singular
    integral, costs two QFTs and one sign: R = QFT (Z_spin Z_sign) QFT^+ , Pi = (1 + R)/2.
    The map also makes the discretisation exponentially accurate in the number of nodes.
  * The jump V acts at each lambda separately, as a rotation of ONE spin qubit controlled by
    the lambda register: exp(-i a V) = Rz(phi) Ry(-2a|rho|) Rz(-phi).
  * On the range of Pi one has H = (V + R V R)/2. Hence e^{-isH} is a Trotter product that
    alternates spin rotations with the reflection R. Unlike circuit C of the GLM version,
    no matrix exponential is computed classically: every gate angle is a value of rho.
  * (1 + iH)^{-1} = int_0^inf e^{-s} e^{-isH} ds with a product-state time register, as in
    circuit C. All bits of s share the Trotter steps, because the angle of Ry is linear in s;
    V anticommutes with Z_spin, so each bit only needs CZ gates around the rotations.
  * x and t enter only through the values of rho, never through the depth of the evolution.
  * Read-out: S = (<X>, <Y>, -<Z>) of the spin qubit when the lambda register shows 0...0,
    i.e. exactly at the point lambda = 0 where M gives the physical spin.

COMPARED WITH THE GLM CIRCUIT
-----------------------------
  RMS error per spin component against the direct PDE solver, exact simulation; CNOTs of the
  largest inversion circuit (circuit C for GLM, D for RH):
                                         RH: error   qubits  CNOTs     GLM: error  qubits  CNOTs
    one soliton, t = 0.5, 3-qubit lambda     0.002     10      608
    one soliton, t = 0 and 1                 0.002     11     2616         0.002     10     ~925
    two solitons, t = 0                      0.005     14    20544         0.003     13    ~1070
    two solitons, t = 1                      0.023     14    20544         0.004     13    ~1070
       same with --trotter-max 120           0.011     14    45240
    4 colliding solitons, t = 0 / 0.1     0.002 / 0.015 15   37504      0.005 / 0.006  14      -
    soliton + radiation, t = 0 / 0.5      0.003 / 0.010 14   12848      0.002 / 0.004  12      -
  * Better than GLM: the lambda grid converges exponentially. Solving the discretised problem
    classically gives errors of 0.003 with 8 nodes and 1e-5 with 16 nodes for one soliton. And
    no matrix exponential has to be compiled classically.
  * Worse than GLM: depth. The number of Trotter steps grows with max|rho|, which is large
    between separated solitons. The GLM circuit hides this cost in classically computed matrices.
  * Radiation at t > 0 converges slowly in the number of nodes (rho oscillates in lambda).
  * Noise (one soliton, t = 0.5, 5 points, CNOT error 0.001, readout error 0.02):
                                  RH                 GLM
        no mitigation             0.218              0.117
        rem + purify              0.010              0.017
        same, 20000 shots         0.028              0.048       (single runs)
    The deeper RH circuit suffers more, but its error is mostly a shrinking of the Bloch vector,
    which purify removes. This relies on depolarising noise; real devices will gain less.
  * Not tested: Classiq's servers and real hardware. The generated Qmod text was simulated and
    agrees with the PennyLane circuit.

EXAMPLES
  python ll_rh_quantum.py                                     # one soliton, exact simulation
  python ll_rh_quantum.py --case two_soliton --frames 21 --t-max 1
  python ll_rh_quantum.py --case pulse --rh-qubits 6          # radiation needs more nodes
  python ll_rh_quantum.py --draw-circuits
  python ll_rh_quantum.py --shots 200000 --noise 0.0001 --readout-error 0.02 --mitigate rem purify
  python ll_rh_quantum.py --backend classiq --dry-run         # then without --dry-run
All other options are those of ll_ist_quantum.py (--help).
"""
import numpy as np

import ll_ist_quantum as ll
from ll_ist_quantum import qml


# ============================================================================
# The discretised Riemann-Hilbert problem
# ============================================================================
def jump(F, x, lam, y_max):
    """Lower-half-plane part of rho(lambda; x, t) and the limit of lambda*rho at infinity.
    F is a ll.Kernel: it holds the measured r(lambda), the poles and residues at time t."""
    node, w = np.polynomial.legendre.leggauss(160)
    y, w = y_max * (node + 1) / 2, y_max * w / 2
    w = w * np.cos(np.pi / 2 * np.clip(3 * y / y_max - 2, 0, 1)) ** 2     # smooth end of the window
    poles = F.c * np.exp(2j * F.lj * x)
    waves = F.r * np.exp(2j * F.lam * x)
    radiation = np.exp(-1j * np.outer(lam, y)) @ (w * (np.exp(1j * np.outer(y, F.lam)) @ waves))
    solitons = (poles / (1j * (lam[:, None] - F.lj))).sum(1)
    return radiation + solitons, -1j * (waves.sum() + poles.sum())


def rh_problem(F, x, n, s, y_max):
    """rho at the nodes lambda_j = s tan(pi j/N), right-hand side b, read-out factor kappa and
    ||H||. A function f is stored as f(lambda_j) (lambda_j + is)/(is kappa), which is an
    isometry; its value at lambda = 0 is kappa times component 0."""
    N = 2 ** n
    j = np.arange(N)
    lam = s * np.tan(np.pi * np.where(j < N // 2, j, j - N) / N)
    lam[N // 2] = 0                                     # this node is lambda = infinity
    rho, at_infinity = jump(F, x, lam, y_max)
    kappa = np.sqrt(N / (np.pi * s))
    b = rho.conj() * (lam + 1j * s) / (1j * s * kappa)
    b[N // 2], rho[N // 2] = np.conj(at_infinity) / (1j * s * kappa), 0
    modes = np.fft.fft(b)
    modes[N // 2:] = 0                                  # P+
    plus = np.fft.ifft(np.fft.fft(np.eye(N), axis=0) * (j < N // 2)[:, None], axis=0)
    block = (np.eye(N) - plus) @ (rho[:, None] * plus)  # P- rho P+ : its norm is ||H||
    return rho, np.fft.ifft(modes), kappa, np.linalg.norm(block, 2)


# ============================================================================
# Circuit D
# ============================================================================
def multiplexed(gate, angles, controls, target):
    """Rotation of target by angles[j], j = value of the control register (first wire = most
    significant bit), as 2^n rotations and 2^n CNOTs (Gray code)."""
    n, N = len(controls), len(angles)
    gray = np.arange(N) ^ (np.arange(N) >> 1)
    sign = np.array([[(-1) ** bin(j & g).count("1") for j in range(N)] for g in gray])
    ops = []
    for i, a in enumerate(sign @ angles / N):
        changed = int(gray[i] ^ gray[(i + 1) % N])
        ops += [gate(a, target), qml.CNOT([controls[n - 1 - (changed.bit_length() - 1)], target])]
    return ops


def reflection(spin, reg):
    """R = QFT (Z_spin Z_sign) QFT^+. Without the swaps of the QFT the sign of the Fourier mode
    is the last wire."""
    to_modes = []
    for i, q in enumerate(reg):
        to_modes.append(qml.Hadamard(q))
        to_modes += [qml.ControlledPhaseShift(-np.pi / 2 ** (k - i), [reg[k], q])
                     for k in range(i + 1, len(reg))]
    return to_modes + [qml.Z(spin), qml.Z(reg[-1])] + [qml.adjoint(o) for o in to_modes[::-1]]


def jump_evolution(rho, fraction, bits, spin, reg):
    """exp(-i fraction s V), where s = sum of (step * bit) over the (wire, step) in bits."""
    phi, size = np.angle(rho), np.abs(rho)
    ops = multiplexed(qml.RZ, -phi, reg, spin)
    # exp(-i a V) = Rz(phi) Ry(-2 a |rho|) Rz(-phi); a bit b = (1 - Z)/2 gives half the angle
    # unconditionally and half with a sign, which CZ provides because Z Ry(u) Z = Ry(-u)
    ops += multiplexed(qml.RY, -fraction * sum(s for _, s in bits) * size, reg, spin)
    for q, s in bits:
        ops += [qml.CZ([q, spin])] + multiplexed(qml.RY, fraction * s * size, reg, spin) + [qml.CZ([q, spin])]
    return ops + multiplexed(qml.RZ, phi, reg, spin)


def circuit_D(rho, b, kappa, m, ds, steps):
    """Wires: 0 reference, 1..m time register (wire 1 = least significant), m+1 spin, then lambda."""
    n = int(np.log2(len(rho)))
    ref, anc, spin = 0, list(range(1, m + 1)), m + 1
    reg = list(range(m + 2, m + 2 + n))
    size = np.linalg.norm(b)
    th = np.arctan(size * kappa)
    psi = np.zeros((2, 2, len(b)), complex)
    psi[0, 1, 0] = np.cos(th)                               # the "1" in 1 + B(0)
    psi[1, 0] = np.sin(th) * b / max(size, 1e-300)
    ops = [qml.StatePrep(psi.ravel() / np.linalg.norm(psi), wires=[ref, spin] + reg)]
    angles = [2 * np.arctan(np.exp(-2 ** k * ds / 2)) for k in range(m)]
    ops += [qml.CRY(a, [ref, q]) for a, q in zip(angles, anc)]
    # s = (k + 1/2) ds in the solution branch (ref = 1), s = 0 in the reference branch
    bits = [(ref, ds / 2)] + [(q, 2 ** k * ds) for k, q in enumerate(anc)]
    R = reflection(spin, reg)
    for i in range(steps):      # e^{-iaV/4} R e^{-iaV/2} R e^{-iaV/4}, neighbouring quarters merged
        ops += jump_evolution(rho, (0.25 if i == 0 else 0.5) / steps, bits, spin, reg) + R
        ops += jump_evolution(rho, 0.5 / steps, bits, spin, reg) + R
    ops += jump_evolution(rho, 0.25 / steps, bits, spin, reg)
    ops += [qml.CRY(-a, [ref, q]) for a, q in zip(angles, anc)] + [qml.Hadamard(ref)]
    return ops, m + 2 + n, spin


def rh_spin(runner, kernels, x, y, wy, m_max, t_cut):
    """Replacement for ll.quantum_spin: S(x,t) from circuit D."""
    a = runner.a
    # the measured r has spacing dlam, so its transform repeats with period 2 pi/dlam
    spacing = abs(kernels[0].lam[1] - kernels[0].lam[0])
    y_max = min(20.0, 1.8 * np.pi / spacing - 2 * a.x_max) if spacing < 0.3 else 0.9 * np.pi / spacing
    problems = [rh_problem(k, pos, a.rh_qubits, a.rh_scale, y_max) for k, pos in zip(kernels, (x, -x))]
    rho, b, kappa, mu = min(problems, key=lambda p: p[3])
    m = int(np.clip(np.ceil(np.log2(t_cut * np.sqrt(1 + mu ** 2) / 0.35)), 3, m_max))
    steps = int(np.clip(np.ceil(a.trotter * np.abs(rho).max()), 1, a.trotter_max))
    ops, n, spin = circuit_D(rho, b, kappa, m, t_cut / 2 ** m, steps)
    p = runner.run(ops, n, spin, "D Riemann-Hilbert",
                   lambda p: p.reshape(3, 2 ** (m + 1), 2, -1)[:, 0, :, 0])
    sx, sy, z, _, ok = ll.bloch_vector(p, "purify" in a.mitigate)
    if p.sum(1).min() <= 0:
        return np.full(3, np.nan), 0.0, mu
    return np.array([sx, sy, -z]), ok, mu


def drawing(n, args):
    """Structure of circuit D with ONE Trotter step; multiplexed rotations shown as boxes."""
    reg_size = args.rh_qubits
    m = n - 2 - reg_size
    names = (["reference"] + [f"time bit {k}" for k in range(m)] + ["output spin"]
             + [f"$\\lambda$ bit {reg_size - 1 - k}" for k in range(reg_size)])
    spin, reg = m + 1, list(range(m + 2, n))

    class Box(qml.operation.Operation):
        num_params = 0

        def __init__(self, text, wires):
            self.text = text
            super().__init__(wires=wires)

        def label(self, decimals=None, base_label=None, cache=None):
            return self.text
    V = [Box("exp(-iaV)", list(range(m + 1)) + [spin] + reg)]
    R = [Box("QFT$^+$", reg), qml.Z(spin), qml.Z(reg[-1]), Box("QFT", reg)]
    cry = [qml.CRY(0.1, [0, q]) for q in range(1, m + 1)]
    gates = ([Box("input", [0, spin] + reg)] + cry + [qml.Barrier(range(n))] + V + R + V + R + V
             + [qml.Barrier(range(n))] + cry + [qml.Hadamard(0)])
    title = ("Circuit D: Riemann-Hilbert inversion. Between the barriers: ONE Trotter step. exp(-iaV) = spin "
             "rotations controlled\nby $\\lambda$ and by the time bits; QFT$^+$ Z Z QFT = Cauchy projector. "
             "Keep runs with every qubit except the output spin = 0")
    return names, gates, title


ll.EXTRA_DRAWINGS["D"] = drawing


def add_options(p):
    p.description = "Landau-Lifshitz equation via a quantum Riemann-Hilbert solver"
    p.set_defaults(output="ll_rh_result")
    p.add_argument("--rh-qubits", type=int, help="lambda register of circuit D; default 4 (pulse 6, noisy/Classiq 3)")
    p.add_argument("--rh-scale", type=float, default=1.0, help="s in lambda = s tan(theta/2)")
    p.add_argument("--trotter", type=float, help="Trotter steps per unit of max|rho|; default 3 (noisy/Classiq 1)")
    p.add_argument("--trotter-max", type=int, default=40)

    def finish(a, small):
        many = a.case == "n_soliton" and a.solitons > 2
        if a.rh_qubits is None:
            a.rh_qubits = (4 if small else 6) if a.case == "pulse" else (3 if small else 4) + many
        if a.trotter is None:
            a.trotter = 1.0 if small else 3.0
        if a.rh_qubits < 2:
            raise SystemExit("--rh-qubits must be at least 2")
    return finish


if __name__ == "__main__":
    ll.main(extend=add_options, inversion=rh_spin)
