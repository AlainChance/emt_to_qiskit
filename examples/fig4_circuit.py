"""Quantum circuit of an electrical circuit, written by emt_to_qiskit.py. Simulator only.

Netlist (kind, first node, second node, value):
    R 2 3 0.05
    C 5 4 0.01
    R 0 5 1.5
    L 2 1 0.0045
    C 0 1 0.0015
    C 0 1 0.0015
    L 4 3 0.0096
    L 4 3 0.0036
    C 0 1 0.009
    L 4 3 0.1
    V 0 6 5
    R 6 3 0.001
Time step: 0.001 s. Energy at the start (100 %): 0.275 J.
The circuit follows the difference from the final state, so the source has no gates.
One excitation stands for a packet of energy. A resistor is measured and reset after every step: a 1, a click, says that
the packet became heat there and then. Every correct shot has exactly one event."""
import sys
from math import pi, sqrt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import XXPlusYYGate
from qiskit_aer import AerSimulator

STEPS, SHOTS = 20, 20000          # STEPS: at most 20, the length of the exact list below

# one qubit for every element that stores energy, one for every resistor
C_5_4 = 0             # capacitor 5-4, 10 mF
L_2_1 = 1             # coil 2-1, 4.5 mH
C_0_1 = 2             # capacitor 0-1, 12 mF (3 in parallel)
L_4_3 = 3             # coil 4-3, 2.551 mH (3 in parallel)
R_2_3 = 4             # resistor 2-3, 50 mohm
R_0_5 = 5             # resistor 0-5, 1.5 ohm
R_6_3 = 6             # resistor 6-3, 1 mohm
WAVES = [C_5_4, L_2_1, C_0_1, L_4_3]
RESISTORS = {"R_2_3": R_2_3, "R_0_5": R_0_5, "R_6_3": R_6_3}


def turn(qc, a, b, angle):
    """share the excitation between two qubits: a -> cos a - sin b, b -> sin a + cos b"""
    qc.append(XXPlusYYGate(2 * angle, pi / 2), [a, b])


def start(qc):
    """the energy at the start: one excitation, shared by the capacitors in proportion to C V^2"""
    qc.x(C_5_4)
    turn(qc, C_5_4, C_0_1, 0.8309155524162)


def time_step(qc):
    """one step of the EMT program"""
    # Kirchhoff's laws: gather every loop in one qubit ...
    turn(qc, C_5_4, L_4_3, -1.4721298197647)
    turn(qc, C_5_4, R_0_5, -0.4947788335326)
    turn(qc, C_5_4, R_6_3, 0.0122596249020)
    turn(qc, L_2_1, C_0_1, 0.0679366703232)
    turn(qc, L_2_1, R_2_3, 0.0742270370767)
    turn(qc, L_2_1, R_6_3, -0.0104864789734)
    # ... change the sign of the gathered part ...
    qc.z(C_5_4)
    qc.z(L_2_1)
    # ... and undo the gathering
    turn(qc, L_2_1, R_6_3, 0.0104864789734)
    turn(qc, L_2_1, R_2_3, -0.0742270370767)
    turn(qc, L_2_1, C_0_1, -0.0679366703232)
    turn(qc, C_5_4, R_6_3, -0.0122596249020)
    turn(qc, C_5_4, R_0_5, 0.4947788335326)
    turn(qc, C_5_4, L_4_3, 1.4721298197647)
    # a coil gives its wave back with the opposite sign; a capacitor just keeps it
    qc.z(L_2_1)
    qc.z(L_4_3)


def build():
    wires = QuantumRegister(7, "q")
    clicks = {name: ClassicalRegister(STEPS, name) for name in RESISTORS}
    end = ClassicalRegister(len(WAVES), "end")
    qc = QuantumCircuit(wires, *clicks.values(), end)
    start(qc)
    for n in range(STEPS):
        time_step(qc)
        for name, qubit in RESISTORS.items():
            qc.measure(qubit, clicks[name][n])       # a click: heat in this resistor at step n + 1
            qc.reset(qubit)
    qc.measure(WAVES, end)                             # found here: the energy is still stored
    return qc


# exact heat of every step, as a share of the energy at the start, from the classical nodal method
EXACT = {
    "R_2_3": [
        5.4962217e-05, 0.0004848894, 0.00130008869, 0.0024278987, 0.00377472775, 0.00523326332, 0.00669054104, 0.00803625706, 0.00917070854, 0.0100117911,
        0.0105005643, 0.0106050132, 0.0103217712, 0.00967572612, 0.00871758445, 0.00751961563, 0.00616992681, 0.0047657156, 0.00340601357, 0.0021844585,
    ],
    "R_0_5": [
        0.00307941536, 0.0195330516, 0.0330457203, 0.0397452988, 0.0412073053, 0.0395490255, 0.0363322673, 0.0325202737, 0.0286495507, 0.0249920995,
        0.0216677026, 0.0187132014, 0.0161227662, 0.0138704121, 0.0119221816, 0.0102424936, 0.00879727335, 0.0075553433, 0.00648889711, 0.00557350868,
    ],
    "R_6_3": [
        6.15664233e-06, 4.51951359e-05, 9.59000536e-05, 0.000146794205, 0.000194047406, 0.000236095191, 0.000271893658, 0.000300465484, 0.000320888796, 0.000332417073,
        0.000334613425, 0.000327455272, 0.000311393772, 0.000287364477, 0.000256751629, 0.000221312083, 0.000183067243, 0.000144173039, 0.000106778906, 7.28869653e-05,
    ],
}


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
        print("\nHeat in every step, % of the energy at the start: shots (exact)\n step   time, s  " + "".join("%18s" % name for name in RESISTORS))
        for n in range(STEPS):
            print("%5d %10.4g  " % (n + 1, (n + 1) * 0.001) + "".join("%10.2f (%5.2f)" % (100 * heat[name][n] / SHOTS, 100 * EXACT[name][n]) for name in RESISTORS))
    print("\nWhere the energy is after %d steps    shots, %%   exact, %%   exact, J" % STEPS)
    rows = [("heat in " + name, sum(heat[name]), sum(EXACT[name][:STEPS])) for name in RESISTORS]
    rows.append(("still stored", stored, max(0, 1 - sum(r[2] for r in rows))))
    for name, number, share in rows:
        p = number / SHOTS
        print("  %-30s %6.2f +- %.2f %8.2f %12.4g" % (name, 100 * p, 100 * sqrt(p * (1 - p) / SHOTS), 100 * share, share * 0.275))
    print("Shots with exactly one event: %d of %d" % (valid, SHOTS))


if __name__ == "__main__":
    main()
