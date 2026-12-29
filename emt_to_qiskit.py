"""From a small electrical circuit to Qiskit code. For teaching, simulator only.

The script asks for a circuit (a list of elements, called a netlist) and for a time step. It shows which part of the
circuit becomes which part of a quantum circuit, writes a Qiskit program that runs on its own, and can start it.
The rules are those of Table 1, "From the EMT program to the quantum circuit", in https://doi.org/10.5281/zenodo.25701563.

    python emt_to_qiskit.py                                        asks for everything; Enter takes the value in brackets
    python emt_to_qiskit.py --netlist FILE --step 1e-3 --steps 20  asks nothing

A netlist has one element per line: kind, first node, second node, value.
    R 2 3 0.05      resistor in ohm
    L 2 1 4.5m      coil in henry (p, n, u, m, k may follow a number)
    C 0 1 12m       capacitor in farad; a fifth entry is its voltage at the start, first node minus second node
    V 0 6 5         constant source in volt, first node minus second node, switched on at time zero
Limits: these four kinds of elements, at most 10 qubits, and no current left in the resistors at the end.
A laptop solves such circuits much faster with a classical program. No quantum advantage is claimed.

Copyright (c) 2026 Alain Chancé. MIT License, see the file LICENSE."""
import argparse, itertools, os, re, subprocess, sys
import numpy as np

VERSION, RELEASED, DOI = "1.0.0", "29 December 2026", "10.5281/zenodo.25684753"
MAX_QUBITS, MAX_STEPS = 10, 500
UNIT = {"R": "ohm", "L": "H", "C": "F", "V": "V"}
WORD = {"R": "resistor", "L": "coil", "C": "capacitor", "V": "source"}
FIG4 = """\
# Test case of the EMT program RE-INTEGRATE: Marthi et al., IEEE PESGM 2025, Fig. 4,
# https://doi.org/10.1109/PESGM52009.2025.11225390
R 2 3 0.05
C 5 4 10e-3
R 0 5 1.5
L 2 1 0.45e-2
C 0 1 1.5e-3
C 0 1 1.5e-3
L 4 3 9.6e-3
L 4 3 3.6e-3
C 0 1 9.0e-3
L 4 3 0.1
V 0 6 5.0
R 6 3 0.001
"""


class Refused(Exception):
    """a circuit that this script does not translate, with the reason"""


# ---------------------------------------------------------------- 1. read the netlist

def number(text):
    m = re.fullmatch(r"([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)\s*([pnuµmk]?)(?:F|H|V|[oO]hm|Ω)?", text)
    try:
        return float(m[1]) * {"": 1, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "k": 1e3}[m[2]]
    except (TypeError, ValueError):
        raise Refused("'%s' is not a number I can read. Examples: 0.05, 4.5e-3, 4.5m, 10u, 2k" % text)


def read_line(line):
    """one element as (kind, first node, second node, value, voltage at the start), or None for an empty line"""
    w = line.split("#")[0].split()
    if not w: return None
    kind = w[0][0].upper()                                          # R1, C3 and so on are read as R, C
    if kind not in UNIT or not re.fullmatch(r"[A-Za-z][0-9]*", w[0]):
        raise Refused("'%s' is not a kind of element I know. Use R, L, C or V." % w[0])
    if len(w) not in ((4, 5) if kind == "C" else (4,)):
        raise Refused("'%s' should read: kind, first node, second node, value (for C also the voltage at the start)." % line.strip())
    if not all(re.fullmatch(r"[A-Za-z0-9]+", n) for n in w[1:3]):
        raise Refused("The name of a node may hold letters and digits only: '%s'." % line.strip())
    if w[1] == w[2]: raise Refused("Both ends of '%s' are at the same node." % line.strip())
    value = number(w[3])
    if kind != "V" and value <= 0: raise Refused("The value of '%s' has to be larger than zero." % line.strip())
    return kind, w[1], w[2], value, number(w[4]) if len(w) == 5 else 0.0


def read_netlist(text):
    return [e for e in map(read_line, text.splitlines()) if e]


# ---------------------------------------------------------------- 2. the circuit without its source

def incidence(branches):
    """one row per node, one column per branch: +1 at the first node, -1 at the second; and one node to ground in each separate part"""
    nodes = sorted({n for b in branches for n in b[1:3]})
    A = np.zeros((len(nodes), len(branches)))
    for k, b in enumerate(branches):
        A[nodes.index(b[1]), k], A[nodes.index(b[2]), k] = 1, -1
    group = list(range(len(nodes)))
    for b in branches:
        i, j = group[nodes.index(b[1])], group[nodes.index(b[2])]
        group = [i if g == j else g for g in group]
    return A, [group.index(g) for g in sorted(set(group))]


class Network:
    """parallel elements of one kind joined; order of the branches: capacitors and coils (waves), then resistors, then sources"""

    def __init__(self, elements):
        if not elements: raise Refused("The list of elements is empty.")
        self.elements, joined = elements, []
        for kind, a, b, x, v0 in elements:
            for j in joined:
                if j["kind"] == kind and {j["a"], j["b"]} == {a, b}:
                    j["parts"].append((x, v0 if j["a"] == a else -v0));  break
            else:
                joined.append({"kind": kind, "a": a, "b": b, "parts": [(x, v0)]})
        for j in joined:
            xs, vs = zip(*j["parts"])
            if j["kind"] == "V" and len(xs) > 1: raise Refused("Two sources lie between the nodes %(a)s and %(b)s. Join them in one line." % j)
            if max(vs) - min(vs) > 1e-12 * max(map(abs, vs)): raise Refused("The parallel capacitors %(a)s-%(b)s start with different voltages." % j)
            j["value"] = sum(xs) if j["kind"] in "CV" else 1 / sum(1 / x for x in xs)
            j["v0"], j["name"] = vs[0], "%(kind)s_%(a)s_%(b)s" % j
        self.waves = [j for j in joined if j["kind"] in "CL"]
        self.resistors, self.sources = [[j for j in joined if j["kind"] == k] for k in "RV"]
        self.qubits, self.branches = self.waves + self.resistors, self.waves + self.resistors + self.sources
        self.m = len(self.qubits)
        if self.m > MAX_QUBITS: raise Refused("This circuit needs %d qubits. The script stops at %d." % (self.m, MAX_QUBITS))
        if not any(j["kind"] == "C" for j in self.waves): raise Refused("There is no capacitor. In this version the energy at the start sits in capacitors.")
        self.A, self.ground = incidence([(j["kind"], j["a"], j["b"]) for j in self.branches])
        self.find_loops();  self.check_start();  self.find_final_state()

    def find_loops(self):
        """currents that obey Kirchhoff's law at every node: one row per loop"""
        _, s, vt = np.linalg.svd(self.A)
        self.loops = vt[np.sum(s > 1e-9):]
        for k, j in enumerate(self.branches):
            if np.abs(self.loops[:, k]).max(initial=0) < 1e-9:
                raise Refused("%s %s-%s is not part of a closed loop, so no current can flow in it. Remove it or connect it." % (WORD[j["kind"]].capitalize(), j["a"], j["b"]))
        if np.linalg.matrix_rank(self.loops[:, :self.m]) < len(self.loops): raise Refused("Sources alone form a loop.")

    def check_start(self):
        """the voltages of the capacitors and sources at time zero have to add up to zero around every loop"""
        k = [i for i, j in enumerate(self.branches) if j["kind"] in "CV"]
        v = np.array([self.branches[i]["v0"] if self.branches[i]["kind"] == "C" else self.branches[i]["value"] for i in k])
        B = self.A[:, k].T
        if np.abs(B @ np.linalg.lstsq(B, v, rcond=None)[0] - v).max() > 1e-9 * np.abs(v).max(initial=1e-300):
            raise Refused("A loop holds only capacitors and sources, and their voltages at the start do not fit together. The current would be infinite. Put a resistor in the loop.")

    def find_final_state(self):
        """voltage of every capacitor in the end. The quantum circuit follows the difference from this state, which has no source"""
        n, b = self.A.shape
        self.final = np.zeros(len(self.waves))
        if self.sources:
            rows, rhs = [np.hstack([np.zeros((n, n)), self.A])], [np.zeros(n)]                     # unknown: voltages of the nodes, currents of the branches
            for k, j in enumerate(self.branches):
                u, i = self.A[:, k].copy(), np.zeros(b)
                if j["kind"] == "C": u[:], i[k] = 0, 1                                             # no current in a capacitor
                if j["kind"] == "R": u, i[k] = u / (1 + j["value"]), -j["value"] / (1 + j["value"])
                rows.append(np.append(u, i)[None]);  rhs.append([j["value"] if j["kind"] == "V" else 0.0])      # a coil has no voltage
            for g in self.ground: rows.append(np.eye(1, n + b, g));  rhs.append([0.0])
            M, r = np.vstack(rows), np.concatenate(rhs)
            x, _, rank, _ = np.linalg.lstsq(M, r, rcond=1e-12)
            top = max(abs(j["value"]) for j in self.sources)
            if np.abs(M @ x - r).max() > 1e-9 * top: raise Refused("The circuit never comes to rest: a source drives a current through coils alone, and it grows without end.")
            if rank < n + b: raise Refused("The final state is not determined, because capacitors in series or coils in a loop have nothing between them. Replace them by one element.")
            volt, current = self.A.T @ x[:n], x[n:]
            for k, j in enumerate(self.resistors):
                if abs(current[len(self.waves) + k] * j["value"]) > 1e-9 * top:
                    raise Refused("In the end a current still flows in the resistor %(a)s-%(b)s. The quantum circuit follows only the difference from the final state, "
                                  "and the heat of that difference would not be the heat of this resistor. Put a capacitor in the path of the current." % j)
            self.final = np.where([j["kind"] == "C" for j in self.waves], volt[:len(self.waves)], 0.0)
        self.start = np.array([j["v0"] for j in self.waves]) - self.final
        self.energies = np.array([j["value"] if j["kind"] == "C" else 0.0 for j in self.waves]) * self.start ** 2 / 2
        self.energy = self.energies.sum()
        if self.energy < 1e-24: raise Refused("Nothing happens: there is no source and no charged capacitor." if not self.sources else "Nothing happens: the capacitors start with their final voltages.")

    # ------------------------------------------------------------ 3. one time step

    def step_matrix(self, h):
        """arriving waves -> leaving waves: 1 - 2Q, Q the projector on the loops in the variables sqrt(Z) i. Capacitors, coils, resistors"""
        Z = np.array([h / (2 * j["value"]) if j["kind"] == "C" else 2 * j["value"] / h if j["kind"] == "L" else j["value"] for j in self.qubits])
        q, _ = np.linalg.qr((self.loops[:, :self.m] * np.sqrt(Z)).T)
        return np.eye(self.m) - 2 * q @ q.T, q

    def natural_times(self):
        """periods and time constants of the circuit, from the eigenvalues of one step"""
        h, w = 1e-3, len(self.waves)
        sign = np.array([1.0 if j["kind"] == "C" else -1.0 for j in self.waves])
        for _ in range(4):
            z = np.linalg.eigvals(sign[:, None] * self.step_matrix(h)[0][:w, :w])
            z = z[(abs(z - 1) > 1e-9) & (abs(z + 1) > 1e-9)]
            s = 2 / h * (z - 1) / (z + 1)                                   # the trapezoidal rule read backwards: exact for every h
            if not len(s): return [], []
            h = 1 / np.exp(np.mean(np.log(abs(s))))
        return sorted(2 * np.pi / s.imag[s.imag > 1e-6 * abs(s)]), sorted(-1 / s.real[-s.real > 1e-6 * abs(s)])

    def nodal(self, h, N):
        """reference: the nodal method of EMT programs on the original list of elements with its sources; it knows neither waves nor loops.
        Heat of every resistor in every step, in joule"""
        el = self.elements
        A, ground = incidence(el)
        kind, x = np.array([e[0] for e in el]), np.array([e[3] for e in el])
        G = np.select([kind == "C", kind == "L", kind == "R"], [2 * x / h, h / (2 * x), 1 / x], 0.0)
        src, n = np.flatnonzero(kind == "V"), len(A)
        Y = np.block([[A * G @ A.T, A[:, src]], [A[:, src].T, np.zeros((len(src), len(src)))]])
        keep = [i for i in range(n + len(src)) if i not in ground]
        inv = np.linalg.inv(Y[np.ix_(keep, keep)])
        hist, heat = np.where(kind == "C", G * np.array([e[4] for e in el]), 0.0), np.zeros((N, len(el)))
        for s in range(N):
            u = np.zeros(n + len(src));  u[keep] = inv @ np.append(A @ hist, x[src])[keep]
            v = A.T @ u[:n]
            hist = np.select([kind == "C", kind == "L"], [2 * G * v - hist, hist - 2 * G * v], 0.0)
            heat[s] = np.where(kind == "R", G * v ** 2 * h, 0.0)
        return np.array([sum((heat[:, k] for k, e in enumerate(el) if e[0] == "R" and {e[1], e[2]} == {j["a"], j["b"]}), np.zeros(N)) for j in self.resistors]).T.reshape(N, -1)


def gather(space, waves):
    """rotations that bring a space of k dimensions into k qubits. Every choice of the k qubits is tried, the shortest list is kept.
    Returns the qubits and the list of (qubit, other qubit, angle)"""
    m, k = space.shape
    best = None
    for pivots in itertools.combinations(range(m), k):
        if k and np.linalg.cond(space[list(pivots)]) > 1e7: continue
        W = space @ np.linalg.inv(space[list(pivots)]) if k else space.copy()       # column c is 1 at its own qubit and 0 at the other chosen ones
        W[abs(W) < 1e-12 * abs(W).max(initial=1)] = 0
        turns, left = [], list(range(k))
        while left:
            c = min(left, key=lambda c: np.count_nonzero(W[:, c]));  left.remove(c);  p = pivots[c]
            for r in sorted((r for r in range(m) if r != p and W[r, c]), key=lambda r: np.count_nonzero(W[r, left])):
                t = np.arctan2(-W[r, c], W[p, c])
                W[[p, r]] = np.cos(t) * W[p] - np.sin(t) * W[r], np.sin(t) * W[p] + np.cos(t) * W[r]
                W[r, c] = 0
                turns.append((p, r, t))
            for d in left: W[p, d] = 0                                              # another vector of the same space
        cost = (len(turns), sum(p >= waves for p in pivots))
        if best is None or cost < best[0]: best = cost, pivots, turns
    return best[1], best[2]


def plan_step(net, h):
    """gather, flip a sign, undo: with the loops (1 - 2Q) or with the nodes (2P - 1), whichever needs fewer rotations"""
    S, q = net.step_matrix(h)
    p = np.linalg.svd(q)[0][:, q.shape[1]:]                                         # what is left beside the loops
    a, b = gather(q, len(net.waves)), gather(p, len(net.waves))
    if len(a[1]) <= len(b[1]): return S, "loop", a[1], list(a[0])
    return S, "node", b[1], [k for k in range(net.m) if k not in b[0]]


# ---------------------------------------------------------------- 4. write the Qiskit program

def write_program(net, h, N, shots, plan, exact):
    S, what, turns, flips = plan
    q = [j["name"] for j in net.qubits]
    text = ['"""Quantum circuit of an electrical circuit, written by emt_to_qiskit.py. Simulator only.', "",
            "Netlist (kind, first node, second node, value):"]
    text += ["    %s %s %s %.10g%s" % (e[0], e[1], e[2], e[3], " %.10g" % e[4] if e[4] else "") for e in net.elements]
    text += ["Time step: %.10g s. Energy at the start (100 %%): %.6g J." % (h, net.energy)]
    if net.sources: text += ["The circuit follows the difference from the final state, so the source has no gates."]
    text += ["One excitation stands for a packet of energy. A resistor is measured and reset after every step: a 1, a click, says that",
             'the packet became heat there and then. Every correct shot has exactly one event."""',
             "import sys", "from math import pi, sqrt", "from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile",
             "from qiskit.circuit.library import XXPlusYYGate", "from qiskit_aer import AerSimulator", "",
             "STEPS, SHOTS = %d, %d%s# STEPS: at most %d, the length of the exact list below" % (N, shots, " " * 10, N), "", "# one qubit for every element that stores energy, one for every resistor"]
    text += ["%s = %d%s# %s" % (n, k, " " * max(2, 18 - len(n)), describe(net.qubits[k])) for k, n in enumerate(q)]
    text += ["WAVES = [%s]" % ", ".join(q[:len(net.waves)]), "RESISTORS = {%s}" % ", ".join('"%s": %s' % (n, n) for n in q[len(net.waves):]), "", "",
             "def turn(qc, a, b, angle):", '    """share the excitation between two qubits: a -> cos a - sin b, b -> sin a + cos b"""',
             "    qc.append(XXPlusYYGate(2 * angle, pi / 2), [a, b])", "", "", "def start(qc):",
             '    """the energy at the start: one excitation, shared by the capacitors in proportion to C V^2"""']
    amp = np.sqrt(net.energies / net.energy) * np.sign(net.start)
    on = [k for k in range(len(amp)) if amp[k]]
    text += ["    qc.x(%s)" % q[on[0]]]
    rest, amp = 1.0, amp * np.sign(amp[on[0]])
    for k in on[1:]:
        text += ["    turn(qc, %s, %s, %.13f)" % (q[on[0]], q[k], np.arcsin(np.clip(amp[k] / np.sqrt(rest), -1, 1)))]
        rest -= amp[k] ** 2
    text += ["", "", "def time_step(qc):", '    """one step of the EMT program"""', "    # Kirchhoff's laws: gather every %s in one qubit ..." % what]
    text += ["    turn(qc, %s, %s, %.13f)" % (q[a], q[b], t) for a, b, t in turns]
    text += ["    # ... change the sign of %s ..." % ("the gathered part" if what == "loop" else "everything else")]
    text += ["    qc.z(%s)" % q[k] for k in flips]
    text += ["    # ... and undo the gathering"]
    text += ["    turn(qc, %s, %s, %.13f)" % (q[a], q[b], -t) for a, b, t in turns[::-1]]
    coils = [n for n, j in zip(q, net.waves) if j["kind"] == "L"]
    if coils: text += ["    # a coil gives its wave back with the opposite sign; a capacitor just keeps it"] + ["    qc.z(%s)" % n for n in coils]
    text += ["", "", "def build():", "    wires = QuantumRegister(%d, \"q\")" % net.m, "    clicks = {name: ClassicalRegister(STEPS, name) for name in RESISTORS}",
             "    end = ClassicalRegister(len(WAVES), \"end\")", "    qc = QuantumCircuit(wires, *clicks.values(), end)", "    start(qc)", "    for n in range(STEPS):", "        time_step(qc)",
             "        for name, qubit in RESISTORS.items():", "            qc.measure(qubit, clicks[name][n])       # a click: heat in this resistor at step n + 1", "            qc.reset(qubit)",
             "    qc.measure(WAVES, end)                             # found here: the energy is still stored", "    return qc", "", "",
             "# exact heat of every step, as a share of the energy at the start, from the classical nodal method", "EXACT = {"]
    for k, j in enumerate(net.resistors):
        v = ["%.9g" % x for x in exact[:, k]]
        text += ['    "%s": [' % j["name"]] + ["        " + ", ".join(v[i:i + 10]) + "," for i in range(0, N, 10)] + ["    ],"]
    text += ["}", "", "", RUN % {"energy": net.energy, "h": h}]
    return "\n".join(text)


RUN = '''\
def run():
    """heat: clicks of every resistor in every step; stored: excitations found at the end; valid: shots with exactly one event"""
    qc = build()
    simulator = AerSimulator(method="statevector", shot_branching_enable=True, seed_simulator=1)
    counts = simulator.run(transpile(qc, simulator, optimization_level=0), shots=SHOTS).result().get_counts()
    heat, stored, valid = {name: [0] * STEPS for name in RESISTORS}, 0, 0
    for key, number in counts.items():
        *clicks, end = [bits[::-1] for bits in key.split()][::-1]
        valid += number * ((end + "".join(clicks)).count("1") == 1)
        stored += number * end.count("1")
        for name, bits in zip(RESISTORS, clicks):
            for n, bit in enumerate(bits):
                heat[name][n] += number * int(bit)
    return heat, stored, valid


def main():
    if "--draw" in sys.argv:
        one = QuantumCircuit(len(WAVES) + len(RESISTORS))
        time_step(one)
        print(one.draw(fold=150))
    heat, stored, valid = run()
    if STEPS <= 40 and RESISTORS:
        print("\\nHeat in every step, %% of the energy at the start: shots (exact)\\n step   time, s  " + "".join("%%18s" %% name for name in RESISTORS))
        for n in range(STEPS):
            print("%%5d %%10.4g  " %% (n + 1, (n + 1) * %(h).10g) + "".join("%%10.2f (%%5.2f)" %% (100 * heat[name][n] / SHOTS, 100 * EXACT[name][n]) for name in RESISTORS))
    print("\\nWhere the energy is after %%d steps    shots, %%%%   exact, %%%%   exact, J" %% STEPS)
    rows = [("heat in " + name, sum(heat[name]), sum(EXACT[name][:STEPS])) for name in RESISTORS]
    rows.append(("still stored", stored, max(0, 1 - sum(r[2] for r in rows))))
    for name, number, share in rows:
        p = number / SHOTS
        print("  %%-30s %%6.2f +- %%.2f %%8.2f %%12.4g" %% (name, 100 * p, 100 * sqrt(p * (1 - p) / SHOTS), 100 * share, share * %(energy).10g))
    print("Shots with exactly one event: %%d of %%d" %% (valid, SHOTS))


if __name__ == "__main__":
    main()
'''


def check_program(text, net, h, N, exact):
    """run the functions of the written file without shots: its step against the matrix, its heat against the nodal method"""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator, Statevector
    space = {"__name__": "written"}
    exec(compile(text, "written", "exec"), space)
    one, first = QuantumCircuit(net.m), QuantumCircuit(net.m)
    space["time_step"](one);  space["start"](first)
    U, psi = Operator(one).data, Statevector(first).data.copy()
    idx, w = [1 << k for k in range(net.m)], len(net.waves)
    sign = np.array([-1.0 if j["kind"] == "L" else 1.0 for j in net.qubits])
    gap_step = np.abs(U[np.ix_(idx, idx)] - sign[:, None] * net.step_matrix(h)[0]).max()
    gap_heat = 0.0
    for n in range(N):
        psi = U @ psi
        gap_heat = max(gap_heat, np.abs(np.abs(psi[idx[w:]]) ** 2 - exact[n]).max(initial=0))
        psi[idx[w:]] = 0
    return gap_step, gap_heat


def gates(text, steps=10):
    """two-qubit gates and their depth for a number of steps, every qubit connected to every other"""
    from qiskit import transpile
    space = {"__name__": "written"}
    exec(compile(text, "written", "exec"), space)
    space["STEPS"] = steps
    t = transpile(space["build"](), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=1)
    return t.count_ops().get("cz", 0), t.depth(lambda i: i.operation.name == "cz")


# ---------------------------------------------------------------- 5. talk to the user

def nice(x, unit):
    if x == 0: return "0 " + unit
    for f, p in ((1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if abs(x) >= f * (1 - 1e-9): break
    return "%.4g %s%s" % (x / f, p, unit)


def describe(j):
    t = "%s %s-%s, %s" % (WORD[j["kind"]], j["a"], j["b"], nice(j["value"], UNIT[j["kind"]]))
    return t + (" (%d in parallel)" % len(j["parts"]) if len(j["parts"]) > 1 else "")


def mapping(net):
    """rows: part of the circuit, qubit, what the qubit does"""
    rows = []
    for k, j in enumerate(net.qubits):
        role = {"C": "keeps its wave until the next step", "L": "keeps its wave, with a Z gate in every step", "R": "starts in 0; measured and reset after every step, a click means heat"}[j["kind"]]
        if k < len(net.waves) and net.energies[k] > 0: role += "; starts with %.1f %% of the energy" % (100 * net.energies[k] / net.energy)
        rows.append((describe(j), "qubit %d" % k, role))
    return rows + [(describe(j), "no qubit", "the circuit follows the difference from the final state") for j in net.sources]


def show_mapping(net):
    print("\nFrom the electrical circuit to the quantum circuit")
    for row in mapping(net): print("  %-44s -> %s: %s" % row)
    if net.sources: print("  final voltages: " + ", ".join("%s %s" % (j["name"], nice(v + 0.0, "V")) for j, v in zip(net.waves, net.final) if j["kind"] == "C"))
    print("  energy at the start (100 %%): %s" % nice(net.energy, "J"))


def suggest_step(net):
    periods, constants = net.natural_times()
    if periods: print("  periods of oscillation: " + ", ".join(nice(t, "s") for t in periods))
    if constants: print("  time constants: " + ", ".join(dict.fromkeys(nice(t, "s") for t in constants)))
    x = min([t / 40 for t in periods] + [t / 2 for t in constants], default=1e-3)
    e = np.floor(np.log10(x))
    return float("%.0e" % min((f * 10 ** e for f in (1, 2, 5, 10)), key=lambda y: abs(np.log(y / x))))


def step_error(net, h, N, finer=32):
    """largest gap in the accumulated heat of a resistor against a step 32 times shorter, in points of the energy"""
    if not net.resistors: return 0.0
    a, b = net.nodal(h, N).cumsum(0), net.nodal(h / finer, N * finer).cumsum(0)[finer - 1::finer]
    return 100 * np.abs(a - b).max() / net.energy


def ask(question, default, convert=str):
    while True:
        try:
            answer = input("%s [%s]: " % (question, default)).strip()
        except EOFError:
            raise SystemExit("\nNo more input: stopped.")
        try:
            return convert(answer) if answer else convert(str(default))
        except (Refused, ValueError) as e:
            print("  " + (str(e) if isinstance(e, Refused) else "Please enter a whole number."))


def ask_circuit():
    while True:
        print("\nThe circuit: Enter for the test case of Fig. 4 of Marthi et al. (2025), the name of a file, or 't' to type it.")
        answer = ask("Circuit", "Fig. 4")
        try:
            if answer == "Fig. 4":
                text = FIG4;  print("\n" + text.rstrip())
            elif answer.lower() == "t":
                print("  One element per line, for example: R 2 3 0.05   Kinds: R, L, C, V. An empty line ends the list.")
                lines = []
                while True:
                    try: line = input("  element %d: " % (len(lines) + 1))
                    except EOFError: line = ""
                    if not line.strip(): break
                    try:
                        if read_line(line): lines.append(line)
                    except Refused as e: print("    " + str(e))
                text = "\n".join(lines)
            else:
                with open(answer, encoding="utf-8") as f: text = f.read()
            return Network(read_netlist(text))
        except OSError: print("  I cannot open a file named '%s'." % answer)
        except Refused as e: print("  I cannot translate this circuit. " + str(e))


def positive(text):
    x = number(re.sub(r"s$", "", text.replace(" ", "")))
    if x <= 0: raise Refused("The time step has to be larger than zero.")
    return x


def whole(lo, hi):
    def f(text):
        n = int(text)
        if not lo <= n <= hi: raise Refused("Please choose a number from %d to %d." % (lo, hi))
        return n
    return f


def program_name(text):
    if not text.endswith(".py"): text += ".py"
    if os.path.basename(text) == os.path.basename(__file__): raise Refused("That would overwrite this script.")
    if not os.path.isdir(os.path.dirname(text) or "."): raise Refused("There is no such folder.")
    return text


def main():
    p = argparse.ArgumentParser(description="From a small electrical circuit to Qiskit code. Without options it asks for everything.")
    p.add_argument("--netlist", help="file with the circuit, or fig4");  p.add_argument("--step", help="time step in s, for example 1e-3")
    p.add_argument("--steps", type=int, default=20);  p.add_argument("--shots", type=int, default=20000)
    p.add_argument("--out", default="my_circuit.py", help="name of the program to write");  p.add_argument("--run", action="store_true", help="start the written program")
    o = p.parse_args()
    talk = o.netlist is None
    if talk:
        print("From an electrical circuit to Qiskit code. Enter takes the value in brackets.")
        net = ask_circuit()
    else:
        net = Network(read_netlist(FIG4 if o.netlist == "fig4" else open(o.netlist, encoding="utf-8").read()))
    show_mapping(net)
    print("\nThe time step");  h0 = suggest_step(net)
    while True:
        h = ask("Time step in s", "%g" % h0, positive) if talk else positive(o.step or "%g" % h0)
        N = ask("Number of steps", 20, whole(1, MAX_STEPS)) if talk else whole(1, MAX_STEPS)(str(o.steps))
        gap = step_error(net, h, N)
        print("  %d steps of %s: %s in all. With steps 32 times shorter the heat of a resistor changes by at most %.2g points of 100." % (N, nice(h, "s"), nice(N * h, "s"), gap))
        if gap <= 1: break
        print("  That is a lot: this step is too long to follow the circuit well.")
        if not talk or ask("Choose another step? y or n", "y").lower().startswith("n"): break
    shots = ask("Number of shots", 20000, whole(100, 1000000)) if talk else whole(100, 1000000)(str(o.shots))
    out = ask("Name of the program to write", "my_circuit.py", program_name) if talk else program_name(o.out)
    if talk and os.path.exists(out) and not ask("%s exists. Overwrite it? y or n" % out, "n").lower().startswith("y"): raise SystemExit("Nothing written.")
    plan, exact = plan_step(net, h), net.nodal(h, N) / net.energy
    text = write_program(net, h, N, shots, plan, exact)
    a, b = check_program(text, net, h, N, exact)
    if not (a < 1e-9 and b < 1e-9): raise SystemExit("The check failed (%.1e, %.1e): nothing written. This is an error of the script, not of the circuit." % (a, b))
    with open(out, "w", encoding="utf-8") as f: f.write(text)
    print("\nWritten: %s\n  %d qubits, %d rotations between two qubits per step" % (out, net.m, 2 * len(plan[2])))
    print("  10 steps: %d two-qubit gates (CZ), two-qubit depth %d, every qubit connected to every other" % gates(text))
    print("  checked: the heat of every step equals that of the nodal method within %.0e of the energy" % max(b, 1e-16))
    if N * shots > 2e6: print("  With %d steps and %d shots the simulator needs minutes; fewer shots are faster." % (N, shots))
    if o.run or (talk and not ask("\nRun it now in the simulator? y or n", "y").lower().startswith("n")):
        sys.stdout.flush()
        subprocess.run([sys.executable, out] + (["--draw"] if talk and net.m <= 8 else []), check=True)


if __name__ == "__main__":
    try: main()
    except Refused as e: raise SystemExit("I cannot translate this circuit. " + str(e))
    except KeyboardInterrupt: raise SystemExit("\nStopped.")
