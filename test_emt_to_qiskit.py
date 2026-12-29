"""Tests of emt_to_qiskit.py: the circuit of Fig. 4, random small circuits, a control, circuits that have to be refused, a typed session.

    python test_emt_to_qiskit.py [number of random circuits]"""
import collections, os, subprocess, sys, tempfile
import numpy as np
import emt_to_qiskit as e

HERE = os.path.dirname(os.path.abspath(__file__))


def program(net, h, N):
    """the written program and the largest gaps: its step against the matrix, its heat against the nodal method"""
    exact = net.nodal(h, N) / net.energy
    text = e.write_program(net, h, N, 1000, e.plan_step(net, h), exact)
    return text, e.check_program(text, net, h, N, exact)


def test_fig4():
    net = e.Network(e.read_netlist(e.FIG4))
    assert net.m == 7 and abs(net.energy - .275) < 1e-12 and np.allclose(net.final, [5, 0, 5, 0])
    for h, N in ((1e-4, 500), (1e-3, 500), (1e-2, 50)):
        gaps = program(net, h, N)[1]
        print("  Fig. 4, step %g s, %d steps: step matrix within %.0e, heat of every step within %.0e of the nodal method" % (h, N, *gaps));  assert max(gaps) < 1e-11
    total = 100 * net.nodal(1e-3, 500).sum(0) / net.energy
    print("  heat after 0.5 s, %:", dict(zip([j["name"] for j in net.resistors], total.round(1).tolist())))


def test_control():
    """the check has to see a circuit in which one resistor has another value"""
    net, other = e.Network(e.read_netlist(e.FIG4)), e.Network(e.read_netlist(e.FIG4.replace("R 2 3 0.05", "R 2 3 0.06")))
    exact = other.nodal(1e-3, 20) / other.energy
    gap = e.check_program(program(net, 1e-3, 20)[0], other, 1e-3, 20, exact)
    print("  control, 0.05 against 0.06 ohm: gaps %.0e and %.0e" % gap);  assert min(gap) > 1e-4


def test_random(number):
    rng, done, refused, worst, sizes, nodes_used = np.random.default_rng(7), 0, collections.Counter(), 0, collections.Counter(), 0
    while done < number:
        n, m, lines = rng.integers(2, 6), rng.integers(3, 12), []
        source = rng.random() < .6
        for k in range(m):
            kind = "V" if source and k == 0 else rng.choice(list("RRLCC"))
            a, b = rng.choice(n, 2, replace=False)
            value = {"R": 10 ** rng.uniform(-2, 3), "L": 10 ** rng.uniform(-5, -1), "C": 10 ** rng.uniform(-7, -2), "V": rng.uniform(-10, 10)}[kind]
            lines.append("%s n%d n%d %.6g" % (kind, a, b, value) + (" %.3g" % rng.uniform(-5, 5) if kind == "C" and rng.random() < .5 else ""))
        try:
            net = e.Network(e.read_netlist("\n".join(lines)))
        except e.Refused as why:
            refused[str(why).split(" n")[0][:60]] += 1;  continue
        h = 10 ** rng.uniform(-6, -2)
        plan = e.plan_step(net, h)
        gaps = program(net, h, 30)[1]
        if max(gaps) > 1e-9: print("\n".join(lines), h, gaps)
        assert max(gaps) < 1e-9
        worst, done = max(worst, *gaps), done + 1;  sizes[net.m] += 1;  nodes_used += plan[1] == "node"
    print("  %d random circuits: largest gap %.0e; qubits: %s; gathered by nodes %d, by loops %d" % (done, worst, dict(sorted(sizes.items())), nodes_used, done - nodes_used))
    print("  refused on the way: %d" % sum(refused.values()));  [print("   %5d  %s" % (c, w)) for w, c in refused.most_common()]


REFUSED = {"a resistor straight across the source": "V 0 1 5\nR 1 2 1\nR 2 0 1\nC 2 0 1m", "capacitor on a source without a resistor": "V 0 1 5\nC 0 1 1m\nR 0 1 1",
           "coil on a source": "V 0 1 5\nL 0 1 1m\nR 0 2 1\nC 2 1 1m", "loose end": "C 0 1 1m 5\nR 0 1 1\nR 1 2 1", "nothing charged": "C 0 1 1m\nR 0 1 1", "no capacitor": "L 0 1 1m\nR 0 1 1",
           "capacitors in series on a source": "V 0 1 5\nR 1 2 1\nC 2 3 1m\nC 3 0 1m", "too many qubits": "\n".join("C 0 %d 1m 1\nR 0 %d 1" % (k, k) for k in range(1, 7)), "unknown kind": "Q 0 1 5",
           "negative value": "R 0 1 -5", "no number": "R 0 1 abc", "missing node": "R 0 5", "both ends at one node": "R 1 1 5", "different voltages in parallel": "C 0 1 1m 5\nC 0 1 1m 2\nR 0 1 1",
           "two sources in parallel": "V 0 1 5\nV 1 0 5\nR 1 2 1\nC 2 0 1m", "empty": ""}


def test_refused():
    for name, text in REFUSED.items():
        try: e.Network(e.read_netlist(text))
        except e.Refused as why: print("  refused, %s: %s" % (name, why));  continue
        raise AssertionError(name)


def test_typed():
    """typed input with mistakes, a step that is too long, and the written program with its shots"""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "typed")
        answers = "nofile.txt\nt\nC 1 0 1u 100\nR 1 0 ten\nR 1 0 50\n\n1m\n20\ny\n5u\n0\n30\n2000\n%s\ny\n" % out
        r = subprocess.run([sys.executable, os.path.join(HERE, "emt_to_qiskit.py")], input=answers, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        for t in ("cannot open", "not a number", "too long", "from 1 to 500", "exactly one event: 2000 of 2000"): assert t in r.stdout, t + "\n" + r.stdout
        print("  typed session: mistakes answered, program written and run, all 2,000 shots with exactly one event")


if __name__ == "__main__":
    test_fig4();  test_control();  test_random(int(sys.argv[1]) if len(sys.argv) > 1 else 200);  test_refused();  test_typed()
    print("all tests passed")
