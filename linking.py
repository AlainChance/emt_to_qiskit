"""Linking short runs: a long surge from one short circuit, measured once and applied many times. Simulator only.

    python linking.py                                             the circuit of Fig. 4 with 0.5 ohm: a block of 10 steps, applied 10 times
    python linking.py --netlist examples/rlc.txt --step 2e-6 --block 10 --times 8 --shots 5000
    python linking.py --step 1e-3 --times 4 --shots 1000 --gate-error 0.2 --compare      the same surge also in one long circuit, both with a gate error of 0.2 %

1. A block of time steps is run with every wave alone as input and with every pair of waves in equal parts.
2. The waves at the end are read directly, which gives their sizes, and after turns by 45 degrees between two waves, which give their relative signs.
3. The counts give two matrices: A, from the waves before the block to the waves after it, and H, from the waves before the block to the heat.
4. The laptop applies them again and again: x -> A x, heat = (H x)^2.

The whole state passes through the laptop at every link, so linking can bring no quantum advantage. It brings length: on a real processor a long circuit
loses most of its shots, a short one does not. Method: Section 2.4 of version 3 of the paper named in README.md. There the
noise of a real processor can be fitted together with the block. Here a short least-squares fit is enough, with or without a gate error.

Copyright (c) 2026 Alain Chancé. MIT License, see the file LICENSE."""
import argparse, itertools, os, sys
import numpy as np
import emt_to_qiskit as emt

MAX_WAVES, MAX_BLOCK, MAX_TIMES = 5, 40, 200
MAX_LONG, MAX_ERROR = 100, 5.0                                                  # steps of one long circuit; gate error in %


# ---------------------------------------------------------------- 1. what is measured

def inputs(w):
    """every wave alone (j, j) and every pair (j, k)"""
    return [(j, j) for j in range(w)] + list(itertools.combinations(range(w), 2))


def readings(w):
    """pairs of waves that are turned by 45 degrees before they are read: none, then neighbours, until all waves are connected"""
    chain = [(j, j + 1) for j in range(w - 1)]
    return [[]] + [r for r in (chain[::2], chain[1::2]) if r]


def follow(qc, program, T, w, heat):
    """T time steps, each with the clicks of all resistors"""
    resistors = qc.num_qubits - w
    for t in range(T):
        program["time_step"](qc)
        for r in range(resistors):
            qc.measure(w + r, heat[t * resistors + r]);  qc.reset(w + r)        # a click: heat in this resistor at this step


def long_circuit(net, program, steps):
    """the whole surge in one circuit, from its own start: for comparison"""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    w, m = len(net.waves), net.m
    heat, end = ClassicalRegister(steps * (m - w), "heat"), ClassicalRegister(w, "end")
    qc = QuantumCircuit(QuantumRegister(m, "q"), heat, end)
    program["start"](qc);  follow(qc, program, steps, w, heat);  qc.measure(range(w), end)
    return qc


def block_circuits(net, program, T):
    """one circuit for every input and every reading. The time step is the one of the written program"""
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    w, m, circuits = len(net.waves), net.m, []
    for (j, k), pairs in itertools.product(inputs(w), readings(w)):
        heat, end = ClassicalRegister(T * (m - w), "heat"), ClassicalRegister(w, "end")
        qc = QuantumCircuit(QuantumRegister(m, "q"), heat, end)
        qc.x(j)
        if k != j: program["turn"](qc, j, k, np.pi / 4)                         # the input: one wave, or two in equal parts
        follow(qc, program, T, w, heat)
        for a, b in pairs: program["turn"](qc, a, b, np.pi / 4)                 # the reading
        qc.measure(range(w), end)
        circuits.append(qc)
    return circuits


def measure(circuits, shots, seed=1, gate_error=0):
    """counts[circuit, outcome]; outcomes: heat of step 1 in every resistor, of step 2, ..., then the waves at the end. Only shots with exactly one event.
    gate_error, in %: after this share of the two-qubit gates (CZ) both qubits are scrambled completely (depolarizing error)"""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    simulator = AerSimulator(method="statevector", shot_branching_enable=True, max_parallel_threads=1)      # for circuits this small more threads take longer
    prepare = lambda qc: transpile(qc, simulator, optimization_level=0)
    if gate_error:                                                              # every shot takes its own errors, so the shots are followed one by one, on all threads
        from qiskit_aer.noise import NoiseModel, depolarizing_error
        noise = NoiseModel();  noise.add_all_qubit_quantum_error(depolarizing_error(gate_error / 100, 2), ["cz"]);  threads = os.cpu_count() or 1
        simulator = AerSimulator(method="statevector", noise_model=noise, max_parallel_threads=threads, max_parallel_shots=threads)
        prepare = lambda qc: transpile(qc, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=1)
    counts = np.zeros((len(circuits), circuits[0].num_clbits))
    for c, qc in enumerate(circuits):
        # every circuit is run alone and with a seed far from the others: in one job all circuits would get the same random numbers
        result = simulator.run(prepare(qc), shots=shots, seed_simulator=1000000 * (100 * seed + c)).result()
        for key, number in result.get_counts().items():
            bits = "".join(key.split())[::-1]
            if bits.count("1") == 1: counts[c, bits.index("1")] += number
    return counts


# ---------------------------------------------------------------- 2. from the counts to the block

def row_of(p, w):
    """the numbers a_1 ... a_w behind the shares (a_1 x_1 + ... + a_w x_w)^2 of one outcome, up to one common sign.
    A single input j gives a_j^2; the pair j, k gives (a_j + a_k)^2 / 2, and so the product a_j a_k"""
    M = np.zeros((w, w))
    for (j, k), share in zip(inputs(w), p):
        M[j, k] = M[k, j] = share if j == k else share - (p[j] + p[k]) / 2
    size, vector = np.linalg.eigh(M)                                            # without scatter M is the table of all products a_j a_k
    return np.sqrt(max(size[-1], 0)) * vector[:, -1]


def common_sign(net, h, H, A):
    """The current of a resistor turns by less than a quarter turn from one step to the next, so its rows follow one another from the known start
    of the block to its end, and the waves at the end follow the last row. The resistor whose current turns least decides.
    Returns the sign and how sure it is: 1 for no turn at all, 0 for a quarter turn"""
    w = len(net.waves);  unit = lambda x: x / max(np.linalg.norm(x), 1e-300)
    first = net.step_matrix(h * 1e-6)[0][w:, :w]                                # current of every resistor for a given state, times a constant
    best = (-1.0, 1.0)
    for r in range(len(first)):
        last, sure = unit(first[r]), 1.0
        for row in H[:, r]:
            row = unit(row) * (1 if row @ last >= 0 else -1)
            sure, last = min(sure, row @ last), row
        end = unit(first[r] @ A) @ last
        best = max(best, (min(sure, abs(end)), 1.0 if end >= 0 else -1.0))
    return best[1], best[0]


def circuits_as_vectors(w):
    """for every circuit the waves at the start, x, and the matrix G of the turns before the reading: the amplitudes at the end are G A x"""
    s = 1 / np.sqrt(2)
    for (j, k), pairs in itertools.product(inputs(w), readings(w)):
        x, G = np.zeros(w), np.eye(w)
        x[[j, k]] = 1 if j == k else s
        for a, b in pairs: G[[a, b]] = s * (G[a] - G[b]), s * (G[a] + G[b])
        yield x, G


def no_energy_lost(H, A):
    """the nearest matrices for which stored energy and heat add up to 1 for every start"""
    u, _, v = np.linalg.svd(np.vstack([H, A]), full_matrices=False)
    return (u @ v)[:len(H)], (u @ v)[len(H):]


def fit(net, h, counts, rounds=4):
    """A and H of the block from the counts. Returns A, H[step, resistor, wave] and how sure the common sign is"""
    w, resistors, turned = len(net.waves), len(net.resistors), readings(len(net.waves))
    n = counts.shape[1] - w;  T, shots = n // resistors, counts.sum(1, keepdims=True);  share = counts / shots
    # first values: one outcome after the other
    p = share.reshape(len(inputs(w)), len(turned), -1)
    H = np.array([row_of(q, w) for q in p[:, :, :n].mean(1).T])                 # the turns at the end do not touch the heat
    A = np.array([row_of(q, w) for q in p[:, 0, n:].T])
    for c, pairs in enumerate(turned):                                          # relative signs: after the turn wave b holds (a + b) / sqrt 2
        for a, b in pairs:
            q, plus, minus = row_of(p[:, c, n + b], w), A[a] + A[b], A[a] - A[b]
            if abs(q @ minus) * np.linalg.norm(plus) > abs(q @ plus) * np.linalg.norm(minus): A[b:] *= -1     # the waves after b turn with it
    H, A = no_energy_lost(H, A)
    # then all circuits together. An amplitude z has to fulfil z^2 = share. Newton's rule gives a better one, (z + share / z) / 2, and all of them
    # together give H and A by linear least squares. Weights: amplitudes near zero count less
    X, G = (np.array(v) for v in zip(*circuits_as_vectors(w)))
    for _ in range(rounds):
        z = np.hstack([X @ H.T, np.einsum("cij,jk,ck->ci", G, A, X)])
        size = np.sqrt(z ** 2 + 1 / shots);  weight, better = abs(z) / size, np.sign(z) * (z ** 2 + share) / (2 * size)
        H = np.array([np.linalg.lstsq(weight[:, [i]] * X, better[:, i], rcond=None)[0] for i in range(n)])
        rows = np.einsum("cij,ck->cijk", G, X).reshape(-1, w * w)
        A = np.linalg.lstsq(weight[:, n:].reshape(-1, 1) * rows, better[:, n:].ravel(), rcond=None)[0].reshape(w, w)
        H, A = no_energy_lost(H, A)
    H = H.reshape(T, resistors, w)
    sign, sure = common_sign(net, h, H, A)
    return sign * A, H, sure


# ---------------------------------------------------------------- 3. link the blocks

def exact_block(net, h, T):
    """A and H from the matrix of one time step, without a quantum circuit: for comparison only"""
    w, S = len(net.waves), net.step_matrix(h)[0]
    M = np.array([1.0 if j["kind"] == "C" else -1.0 for j in net.waves])[:, None] * S[:w, :w]
    return np.linalg.matrix_power(M, T), np.array([S[w:, :w] @ np.linalg.matrix_power(M, t) for t in range(T)])


def link(net, A, H, times):
    """apply the block again and again. Returns the heat of every step, the share still stored after every block, and the voltages of the capacitors at the links"""
    x = np.sqrt(net.energies / net.energy) * np.sign(net.start);  heat, stored, states = [], [1.0], [x]
    for _ in range(times):
        heat.append((H @ x) ** 2);  x = A @ x;  stored.append(x @ x);  states.append(x)
    volts = {j["name"]: net.final[k] + np.array(states)[:, k] * np.sqrt(2 * net.energy / j["value"]) + 0.0 for k, j in enumerate(net.waves) if j["kind"] == "C"}
    return np.concatenate(heat), np.array(stored), volts


def distance(heat, stored, exact_heat, exact_stored):
    """how far the shares are from the exact ones: half the sum of all differences, that is the energy in the wrong place"""
    return (abs(heat - exact_heat).sum() + abs(stored - exact_stored)) / 2


def linked(net, h, T, times, shots, seed=1, draws=20, gate_error=0, compare=False):
    """everything in one call. Standard errors: the counts are drawn again 'draws' times.
    compare: the same surge also in one long circuit, with as many shots as all circuits of the block together"""
    w = len(net.waves)
    if not net.resistors: raise emt.Refused("Linking needs a resistor: its clicks give the common sign of the waves.")
    if w > MAX_WAVES: raise emt.Refused("This circuit has %d waves and would need %d circuits. Linking stops at %d waves." % (w, len(inputs(w)) * len(readings(w)), MAX_WAVES))
    for value, top, word in ((T, MAX_BLOCK, "steps of a block"), (times, MAX_TIMES, "applications")):
        if not 1 <= value <= top: raise emt.Refused("The number of %s has to lie between 1 and %d." % (word, top))
    if shots < 100: raise emt.Refused("Use at least 100 shots for every circuit.")
    if not 0 <= gate_error <= MAX_ERROR: raise emt.Refused("The gate error has to lie between 0 and %g %%." % MAX_ERROR)
    if compare and T * times > MAX_LONG: raise emt.Refused("One long circuit of %d steps would take too long. For the comparison use at most %d steps, blocks times applications." % (T * times, MAX_LONG))
    ideal = exact_block(net, h, T)
    if common_sign(net, h, ideal[1], ideal[0])[1] < .1: raise emt.Refused("The current of every resistor turns too far from one step to the next, so its sign cannot be followed. Take a shorter time step.")
    exact = net.nodal(h, 1) / net.energy
    text = emt.write_program(net, h, 1, 1, emt.plan_step(net, h), exact);  program = {"__name__": "written"};  exec(compile(text, "written", "exec"), program)
    circuits = block_circuits(net, program, T);  counts = measure(circuits, shots, seed, gate_error)
    if not (counts.sum(1) >= 50).all(): raise emt.Refused("Too few shots with exactly one event are left. Take a smaller gate error, shorter blocks or more shots.")
    A, H, sure = fit(net, h, counts);  rng = np.random.default_rng(seed)
    again = [link(net, *fit(net, h, np.array([rng.multinomial(int(c.sum()), c / c.sum()) for c in counts]).astype(float))[:2], times) for _ in range(draws)]
    heat, stored, volts = link(net, A, H, times);  e_heat, e_stored, e_volts = link(net, *ideal, times)
    so_far = lambda x: x.reshape(times, T, -1).sum(1).cumsum(0)                 # heat of every resistor up to every link
    gates, depth = emt.gates(text, T);  every = link(net, *exact_block(net, h, 1), T * times)                # the exact surge step by step, for the lines of the figure
    one = None
    if compare:
        total = shots * len(circuits);  c = measure([long_circuit(net, program, T * times)], total, seed + 50, gate_error)[0];  n = c.sum()
        if n < 50: raise emt.Refused("Only %d shots of the long circuit have exactly one event. Take a smaller gate error, fewer steps or more shots." % n)
        p = c / n;  w_ = len(c) - w;  o_heat = so_far(p[:w_].reshape(T * times, -1));  g = emt.gates(text, T * times)
        one = dict(shots=total, valid=n / total, heat=o_heat, heat_error=np.sqrt(o_heat * (1 - o_heat) / n), stored=p[w_:].sum(), stored_error=np.sqrt(p[w_:].sum() * (1 - p[w_:].sum()) / n), gates=g[0], depth=g[1],
                   distance=distance(o_heat[-1], p[w_:].sum(), so_far(e_heat)[-1], e_stored[-1]))
    off = lambda x: distance(so_far(x[0])[-1], x[1][-1], so_far(e_heat)[-1], e_stored[-1])
    return dict(one=one, gate_error=gate_error, distance=off((heat, stored)), distance_error=np.std([off(x) for x in again]), circuits=len(circuits), shots=shots, T=T, times=times, h=h, A=A, H=H, exact_A=ideal[0], sure=sure, gates=gates, depth=depth, valid=counts.sum() / (shots * len(circuits)),
                resistors=[j["name"] for j in net.resistors], heat=so_far(heat), heat_error=np.std([so_far(x[0]) for x in again], 0), exact_heat=so_far(e_heat),
                stored=stored, stored_error=np.std([x[1] for x in again], 0), exact_stored=e_stored,
                volts=volts, volts_error={n: np.std([x[2][n] for x in again], 0) for n in volts}, exact_volts=e_volts,
                every_step=dict(volts=every[2], heat=every[0].cumsum(0)))


def report(r):
    print("%d circuit%s of %d steps, %d shots each. A block takes up to about %d two-qubit gates (CZ) with two-qubit depth %d, if every qubit is connected to every other." % (r["circuits"], "s" * (r["circuits"] > 1), r["T"], r["shots"], r["gates"], r["depth"]))
    print("The block is applied %d times: %d steps, %s. Shots with exactly one event: %.0f %%." % (r["times"], r["T"] * r["times"], emt.nice(r["T"] * r["times"] * r["h"], "s"), 100 * r["valid"]))
    print("\nVoltage of the capacitors at the links: linked (exact)\n   time, s  " + "".join("%22s" % n for n in r["volts"]))
    for k in range(r["times"] + 1):
        print("%10.4g  " % (k * r["T"] * r["h"]) + "".join("%13.4g (%6.4g)" % tuple(np.round([r["volts"][n][k], r["exact_volts"][n][k]], 9) + 0.0) for n in r["volts"]))
    print("\nWhere the energy is at the end       linked, %   exact, %")
    for k, n in enumerate(r["resistors"]): print("  %-30s %6.2f +- %.2f %8.2f" % ("heat in " + n, 100 * r["heat"][-1, k], 100 * r["heat_error"][-1, k], 100 * r["exact_heat"][-1, k]))
    print("  %-30s %6.2f +- %.2f %8.2f" % ("still stored", 100 * r["stored"][-1], 100 * r["stored_error"][-1], 100 * r["exact_stored"][-1]))
    if r["one"]: report_long(r)


def report_long(r):
    o = r["one"];  N = r["T"] * r["times"]
    print("\nThe same surge in one circuit of %d steps, %d shots; gate error in both: %g %%" % (N, o["shots"], r["gate_error"]))
    print("                                   one circuit     linked    exact")
    for k, n in enumerate(r["resistors"]): print("  %-30s %9.2f %10.2f %8.2f" % ("heat in " + n + ", %", 100 * o["heat"][-1, k], 100 * r["heat"][-1, k], 100 * r["exact_heat"][-1, k]))
    print("  %-30s %9.2f %10.2f %8.2f" % ("still stored, %", 100 * o["stored"], 100 * r["stored"][-1], 100 * r["exact_stored"][-1]))
    print("  %-30s %9.2f %10.2f" % ("energy in the wrong place, %", 100 * o["distance"], 100 * r["distance"]))
    print("  %-30s %9.0f %10.0f" % ("shots with exactly one event, %", 100 * o["valid"], 100 * r["valid"]))
    print("  %-30s %9d %10d" % ("two-qubit gates, about", o["gates"], r["gates"]))
    print("  %-30s %9d %10d" % ("two-qubit depth, about", o["depth"], r["depth"]))


def main():
    p = argparse.ArgumentParser(description="A long surge from one short circuit, measured once and applied many times.")
    p.add_argument("--netlist", help="file with the netlist; without it the circuit of Fig. 4 with 0.5 ohm");  p.add_argument("--step", help="time step in s, or auto", default="auto")
    p.add_argument("--block", type=int, default=10, help="steps of a block");  p.add_argument("--times", type=int, default=10, help="how often the block is applied")
    p.add_argument("--shots", type=int, default=5000, help="shots of every circuit")
    p.add_argument("--gate-error", type=float, default=0, help="error of a two-qubit gate in %%, 0 to 5");  p.add_argument("--compare", action="store_true", help="also run the whole surge in one long circuit");  p.add_argument("--seed", type=int, default=1, help="another number gives other random shots")
    a = p.parse_args()
    try:
        text = open(a.netlist, encoding="utf-8").read() if a.netlist else emt.FIG4.replace("R 6 3 0.001", "R 6 3 0.5")
        net = emt.Network(emt.read_netlist(text));  h = emt.suggest_step(net) if a.step == "auto" else emt.positive(a.step)
        report(linked(net, h, a.block, a.times, a.shots, seed=a.seed, gate_error=a.gate_error, compare=a.compare))
    except (emt.Refused, OSError, ValueError) as why: sys.exit(str(why))


if __name__ == "__main__":
    main()
