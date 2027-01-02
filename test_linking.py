"""Tests of linking.py: the block found from exact shares, random small circuits, a control, circuits that have to be refused, runs with shots, with a gate error, and in one long circuit.

    python test_linking.py [number of random circuits]"""
import itertools, sys
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import emt_to_qiskit as e
import linking as K


def shares(net, h, T):
    """exact shares of every outcome of every circuit, from the gates of the written program: no shots, and no use of the matrices of linking.py"""
    text = e.write_program(net, h, 1, 1, e.plan_step(net, h), net.nodal(h, 1) / net.energy);  P = {"__name__": "written"};  exec(compile(text, "written", "exec"), P)
    w, m = len(net.waves), net.m;  one = [1 << k for k in range(m)]
    def gates(f): qc = QuantumCircuit(m);  f(qc);  return Operator(qc).data[np.ix_(one, one)]          # one excitation stays one excitation
    step, out = gates(P["time_step"]), []
    for (j, k), pairs in itertools.product(K.inputs(w), K.readings(w)):
        x = np.eye(m)[j].astype(complex)
        if j != k: x = gates(lambda qc: P["turn"](qc, j, k, np.pi / 4)) @ x
        row = []
        for _ in range(T): x = step @ x;  row += list(abs(x[w:]) ** 2);  x[w:] = 0
        def turns(qc):
            for a, b in pairs: P["turn"](qc, a, b, np.pi / 4)
        out.append(row + list(abs(gates(turns) @ x)[:w] ** 2))
    return np.array(out)


def gaps(net, h, T, times):
    """found from exact shares: the linked surge against the nodal method, which knows neither waves nor blocks"""
    A, H, sure = K.fit(net, h, shares(net, h, T));  heat, stored, _ = K.link(net, A, H, times)
    ideal = K.exact_block(net, h, T);  exact = net.nodal(h, T * times) / net.energy
    return abs(heat - exact).max(), abs(stored[-1] - (1 - exact.sum())), abs(A - ideal[0]).max(), K.common_sign(net, h, ideal[1], ideal[0])[1]


def test_examples():
    for name, h in (("fig4", 1e-3), ("fig4_coupled", 1e-3), ("rlc", 2e-6), ("rc", 5e-6)):
        with open("examples/%s.txt" % name) as f: net = e.Network(e.read_netlist(f.read()))
        g = gaps(net, h, 10, 10);  print("  %-13s 10 blocks of 10 steps: heat of every step within %.0e of the nodal method, energy still stored %.0e, matrix with its signs %.0e" % (name, *g[:3]));  assert max(g[:3]) < 1e-9


def test_random(number):
    rng, done, worst, passed, sizes = np.random.default_rng(11), 0, 0, 0, {}
    while done < number:
        lines = []
        for k in range(rng.integers(3, 9)):
            kind = "V" if k == 0 and rng.random() < .5 else rng.choice(list("RRLCC"));  a, b = rng.choice(rng.integers(2, 5), 2, replace=False)
            value = {"R": 10 ** rng.uniform(-1, 2), "L": 10 ** rng.uniform(-4, -2), "C": 10 ** rng.uniform(-5, -3), "V": 5}[kind]
            lines.append("%s n%d n%d %.6g" % (kind, a, b, value) + (" %.3g" % rng.uniform(1, 5) if kind == "C" and rng.random() < .5 else ""))
        try: net = e.Network(e.read_netlist("\n".join(lines)))
        except e.Refused: continue
        if not net.resistors or len(net.waves) > 4: continue
        periods, constants = net.natural_times();  h = min([t / 40 for t in periods] + [t / 2 for t in constants], default=1e-3)
        g = gaps(net, h, 6, 4)
        if g[3] < .1: passed += 1;  continue                                                          # linked() refuses these: the sign cannot be followed
        if max(g[:2]) > 1e-7: print("\n".join(lines), h, g)
        assert max(g[:2]) < 1e-7;  worst, done = max(worst, *g[:2]), done + 1;  sizes[len(net.waves)] = sizes.get(len(net.waves), 0) + 1
    print("  %d random circuits: largest gap %.0e; waves: %s; %d more have a current that turns too far in a step" % (done, worst, dict(sorted(sizes.items())), passed))


def test_control():
    """wrong data have to give a wrong surge: two inputs exchanged"""
    with open("examples/fig4_coupled.txt") as f: net = e.Network(e.read_netlist(f.read()))
    p = shares(net, 1e-3, 10);  q = len(K.readings(4));  p[[*range(q), *range(q, 2 * q)]] = p[[*range(q, 2 * q), *range(q)]]
    A, H, _ = K.fit(net, 1e-3, p);  gap = abs(K.link(net, A, H, 10)[1][1] - K.link(net, *K.exact_block(net, 1e-3, 10), 10)[1][1])
    print("  control, two inputs exchanged: energy still stored after one block off by %.2f" % gap);  assert gap > .05


def test_refused():
    good = "R 1 0 50\nC 1 0 1u 100"
    for name, text, T, times, shots in (("no resistor", "C 1 0 1u 100\nL 1 0 1m", 10, 10, 1000), ("block too long", good, 41, 10, 1000), ("no application", good, 10, 0, 1000), ("few shots", good, 10, 10, 5)):
        try: K.linked(e.Network(e.read_netlist(text)), 1e-6, T, times, shots)
        except e.Refused as why: print("  refused, %s: %s" % (name, why));  continue
        raise AssertionError(name)


def test_independent():
    """the scatter of the circuits has to be independent: added up over all circuits, the counts scatter as those of as many separate shots"""
    with open("examples/fig4.txt") as f: net = e.Network(e.read_netlist(f.read()))
    p = shares(net, 1e-3, 10);  text = e.write_program(net, 1e-3, 1, 1, e.plan_step(net, 1e-3), net.nodal(1e-3, 1) / net.energy);  P = {"__name__": "written"};  exec(compile(text, "written", "exec"), P)
    c = np.array([K.measure(K.block_circuits(net, P, 10), 2000, seed).sum(0) for seed in (1, 2, 3)]);  q = 2000 * p.sum(0);  many = q > 20
    chi = ((c - q)[:, many] ** 2 / q[many]).mean();  print("  scatter of the counts added up over 30 circuits: %.2f times that of independent shots" % chi);  assert .5 < chi < 1.6


def test_shots():
    with open("examples/fig4_coupled.txt") as f: net = e.Network(e.read_netlist(f.read()))
    r = K.linked(net, 1e-3, 10, 10, 5000);  volt = max(abs(r["volts"][n] - r["exact_volts"][n]).max() for n in r["volts"])
    heat = abs(r["heat"][-1] - r["exact_heat"][-1]);  print("  %d circuits, %d shots each, 100 steps: voltages within %.3f V, heat within %.1f points of 100" % (r["circuits"], r["shots"], volt, 100 * heat.max()))
    assert r["circuits"] == 30 and r["valid"] == 1 and volt < .15 and (heat < 5 * r["heat_error"][-1] + 1e-3).all()


def test_long_and_gate_error():
    """the long circuit without noise gives the heat of the nodal method; a gate error takes away shots, more of them in the long circuit"""
    with open("examples/rlc.txt") as f: net = e.Network(e.read_netlist(f.read()))
    clean, noisy = (K.linked(net, 2e-6, 10, 3, 2000, gate_error=g, compare=True) for g in (0, .5));  one = clean["one"]
    assert one["valid"] == clean["valid"] == 1 and (abs(one["heat"] - clean["exact_heat"]) < 5 * one["heat_error"] + 1e-3).all() and one["shots"] == 2000 * clean["circuits"]
    for r in (noisy, noisy["one"]):                                               # the share of valid shots cannot be far below that of circuits without any error
        none = (1 - .005) ** r["gates"];  assert none - .03 < r["valid"] < 1
    assert noisy["one"]["valid"] < noisy["valid"] - .1
    print("  one long circuit: heat within 5 standard errors of the nodal method; valid shots with a gate error of 0.5 %%: block %.0f %%, long circuit %.0f %%" % (100 * noisy["valid"], 100 * noisy["one"]["valid"]))
    for k, text in ((dict(gate_error=9), "gate error"), (dict(compare=True), "long circuit")):
        try: K.linked(net, 2e-6, 10, 20, 1000, **k)
        except e.Refused as why: assert text in str(why);  continue
        raise AssertionError(k)


if __name__ == "__main__":
    test_examples();  test_random(int(sys.argv[1]) if len(sys.argv) > 1 else 60);  test_control();  test_refused();  test_independent();  test_shots();  test_long_and_gate_error()
    print("all tests passed")
