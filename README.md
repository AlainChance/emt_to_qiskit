# From a small electrical circuit to Qiskit code

Version 1.1.0, 2 January 2027, https://doi.org/10.5281/zenodo.25876854

Author: Alain Chancé, MOLKET SAS, https://orcid.org/0009-0004-3619-2267. MIT License.

Also at https://github.com/AlainChance/emt_to_qiskit

`emt_to_qiskit.py` asks for an electrical circuit and a time step, shows which part of the circuit becomes which part of a quantum circuit, and writes a Qiskit program that runs on its own in the Aer simulator. It is made for teaching and for very small circuits. Nothing is sent to a quantum processor. A laptop solves such circuits much faster with a classical program, and no quantum advantage is claimed.

The same functions can be used in three ways: from the command line, in a notebook, and on a page in the browser.

![The page after a run of the test case: the netlist, the circuit, and the heat in every step](images/page.png)

*The page after a run of the test case. Grey: the classical nodal method. Blue: 20,000 shots of the quantum circuit in the simulator.*

## Start

```
pip install -r requirements.txt
python emt_to_qiskit.py
```

Press Enter at every question to get the test case: the circuit of Fig. 4 of P. R. V. Marthi et al., IEEE PESGM 2025, https://doi.org/10.1109/PESGM52009.2025.11225390. Without questions:

```
python emt_to_qiskit.py --netlist examples/rlc.txt --step 2e-6 --steps 20 --out rlc.py --run
```

The script itself needs only numpy, qiskit and qiskit-aer. `requirements.txt` holds these and what the notebook and the page need, in the tested versions.

## The notebook

```
jupyter lab emt_to_qiskit.ipynb
```

`emt_to_qiskit.ipynb` uses the same functions and explains every step: a drawing of the circuit, the choice of the time step, the matrix and the gates of one step, single shots, the heat in every step on three scales, the linking of short runs, one long circuit against linked blocks, and nine things to try with short answers. To use another circuit, change the list in section 1 and run all cells.

## The Gradio interface

```
python emt_to_qiskit_gradio.py
```

Then open the address it prints, http://127.0.0.1:7860. The page starts with the test case.

- **Load configuration** brings back a saved configuration: netlist, time step, number of steps and shots, scale of the figure. The circuit is checked at once; no shots are run.
- **Check the circuit** checks the entries on the page without saving or running anything.
- **Save configuration and run** saves the entries under the name in the first field and starts the simulator. A new name makes a new configuration; an existing name is saved over. Without the tick at "Run simulation" the configuration is only saved. A circuit that cannot be translated is neither saved nor run, and the page says why.
- **Restore the originals** brings back the configurations that came with the interface, if you changed or deleted them. It names them and asks first. Configurations under your own names stay.

The originals are in the folder `original_configurations`, and the interface never writes to it. They can also be restored by hand:

```
cp original_configurations/*.json configurations/
```

The nine exercises of the notebook are in the list, with the question at the top of the netlist and the answers at the end of the notebook. Load one, then press "Save configuration and run".

| configuration | exercise |
|---|---|
| `exercise_1_rc` | the smallest circuit |
| `exercise_2_rlc` | an oscillation |
| `exercise_3_long_step` | a time step that is too long: 50 steps of 10 ms |
| `exercise_4_few_shots`, `exercise_4_many_shots` | 2,000 and 200,000 shots; the second takes about a minute |
| `exercise_5_coupled` | two branches that act on each other |
| `exercise_6_refused` | a resistor straight across the source: refused with a reason, as it should be |
| `exercise_7_same_scale`, `exercise_7_log_scale` | the same run on two scales |
| `exercise_8_linking` | a long surge from short circuits, in the tab Linking short runs |
| `exercise_9_one_or_linked` | the same surge in one long circuit and from linked blocks, with and without a gate error |

The tab **Linking short runs** measures one block of steps and applies it many times, see below. It can add a gate error and run the same surge in one long circuit for comparison. Its own entries are not saved. The other tabs show the heat in every step, which part becomes which qubit, the choice of the time step, the matrix and the gates of one step, and the Qiskit program, which can be copied or downloaded. When a configuration is loaded or checked, the tab Heat shows the nodal method alone, in grey; a run adds the shots of the quantum circuit in blue. The scale of the figure can be changed without a new run.

The configurations are Json files in the folder `configurations`; the results are not saved. The page is served on this computer only, and your circuits stay there. Gradio itself loads one small script from cdnjs.cloudflare.com when the page opens. If the page stays on "Loading" when it is opened for the first time, load it again.

## The netlist

One element per line: kind, first node, second node, value.

| line | meaning |
|---|---|
| `R 2 3 0.05` | resistor of 0.05 ohm between the nodes 2 and 3 |
| `L 2 1 4.5m` | coil of 4.5 mH |
| `C 0 1 12m` | capacitor of 12 mF, not charged at the start |
| `C 1 0 1u 100` | capacitor of 1 uF, charged to 100 V at the start (node 1 minus node 0) |
| `V 0 6 5` | constant source of 5 V (node 0 minus node 6), switched on at time zero |

`p`, `n`, `u`, `m` and `k` may follow a number. A `#` starts a comment.

## The rules

They are those of Table 1 in "Where a surge turns into heat", https://doi.org/10.5281/zenodo.25851659.

| in the electrical circuit | in the quantum circuit |
|---|---|
| parallel elements of one kind | joined to one element |
| capacitor | one qubit, which keeps its wave until the next step |
| coil | one qubit and a Z gate in every step |
| resistor | one qubit that starts in 0 and is measured and reset after every step; a click means heat |
| Kirchhoff's laws | rotations that gather each loop (or each node, if that is shorter) in one qubit, Z gates, and the same rotations undone |
| constant source | no qubit: the circuit follows the difference from the final state |
| energy at the start | one X gate, and rotations that share the excitation between the capacitors |

One shot follows one packet of energy. It ends with exactly one event: a click in a resistor, or an excitation found at the end, which means that the energy is still stored. The histogram of many shots is the heat of every resistor, step by step.

## Linking short runs

New in version 1.1.0. A long surge needs a long circuit, and on a real processor a long circuit loses most of its shots. `linking.py` goes around this: it measures one block of time steps once and applies it again and again on the laptop. The method, with runs on a quantum processor, is in Section 2.4 and Section 3.5 of the paper (see How to cite).

```
python linking.py --netlist examples/fig4_coupled.txt --step 1e-3 --block 10 --times 10 --shots 5000
```

1. At the end of a step the waves hold everything the circuit remembers: sqrt(C/2) v for every capacitor and sqrt(L/2) i for every coil. Their squares are the stored energies.
2. The block starts with each wave alone and with each pair of waves in equal parts. At the end the waves are read directly, and again after turns by 45 degrees between two waves. This gives the sizes and the relative signs. For n waves there are n (n + 1) / 2 inputs and at most 3 readings: 6 circuits for two waves, 30 for four.
3. A least-squares fit turns the counts into two matrices: A, from the waves before the block to the waves after it, and H, to the heat. They can neither create nor lose energy.
4. One common sign of A is left. The clicks settle it: the current of a resistor turns by less than a quarter turn from one step to the next, so its sign can be followed through the block.
5. The laptop applies the block: x becomes A x, and the heat is (H x)^2. The voltages of the capacitors come with their signs.

**No quantum advantage is possible in this way**, because the whole state passes through the laptop at every link. Linking brings length.

### One long circuit against linked blocks

```
python linking.py --netlist examples/fig4_coupled.txt --step 1e-3 --block 10 --times 4 --shots 1000 --gate-error 0.5 --compare
```

This follows 40 steps of the circuit with 0.5 ohm at the source in both ways, with the same number of shots in all. The gate error is a simple picture of a real processor: after this share of the two-qubit gates (CZ) both qubits are scrambled. Real processors have further errors.

Mean of four repeats, `--seed 1` to `--seed 4`:

| gate error | energy in the wrong place, one circuit | the same, linked blocks | shots with exactly one event, one circuit | the same, linked blocks | largest error of a voltage, linked blocks |
|---|---|---|---|---|---|
| 0 | 0.3 % | 0.5 % | 100 % | 100 % | 0.03 to 0.07 V |
| 0.2 % | 1.6 % | 0.7 % | 35 % | 77 % | 0.06 to 0.11 V |
| 0.5 % | 5.2 % | 1.8 % | 8 % | 52 % | 0.11 to 0.24 V |

The long circuit has about 726 two-qubit gates with two-qubit depth 484, a circuit of the block up to about 186 with depth 124, if every qubit is connected to every other. Without noise the long circuit is closer on average, because all its shots follow the same surge. With a gate error the linked blocks were closer in all eight repeats. "Energy in the wrong place" is half the sum of all differences from the exact shares after 40 steps. One circuit gives no voltages.

It works for every circuit that the script accepts, with at least one resistor and at most 5 capacitors and coils.

## What the script checks

- **The time step.** The heat is calculated again with steps 32 times shorter. If the heat of a resistor changes by more than 1 point of 100, the script says that the step is too long.
- **The written program.** Before the file is saved, its gates are compared with the matrix of the step, and the heat of every step with the nodal method that classical programs use. The nodal method works on the original list of elements with its source and knows neither waves nor loops. "Exact" in the output means: equal to the nodal method with the same time step.

## Limits

- Resistors, coils, capacitors and constant voltage sources only. No lines, no switches.
- At most 10 qubits (one for each capacitor, coil and resistor after joining) and 500 steps.
- With a source, no current may be left in the resistors at the end. The circuit follows the difference from the final state, and otherwise the heat of this difference would not be the heat of the resistors. The script refuses such a circuit and says why.
- The energy at the start sits in capacitors, not in coils.
- The shots of one circuit give shares of the energy, not voltages. Linking gives the voltages.
- Time: the test case takes a few seconds for 20 steps and about 6 minutes for 500 steps, both with 20,000 shots on one thread of a laptop. Linking takes about 25 seconds for four waves, with 30 circuits of 10 steps and 5,000 shots each, however often the block is applied. The comparison of 40 steps with a gate error takes one to two minutes on 16 threads.

## Files

| file | content |
|---|---|
| `emt_to_qiskit.py` | the script |
| `emt_to_qiskit.ipynb`, `notebook_figures.py` | the notebook, saved with its results, and its drawings |
| `emt_to_qiskit_gradio.py`, `configurations/` | the Gradio interface and its saved configurations: `fig4`, `fig4_coupled`, `rc`, `rlc` and the exercises |
| `linking.py` | linking short runs: one block measured, then applied many times; comparison with one long circuit |
| `original_configurations/` | the originals of these configurations |
| `examples/fig4.txt` | the test case; `examples/fig4_circuit.py` is the program written for it |
| `examples/fig4_coupled.txt` | the same with 0.5 ohm at the source, so that the two branches act on each other |
| `examples/rc.txt`, `examples/rlc.txt` | the two smallest cases, with two and three qubits |
| `images/` | the picture in this file |
| `requirements.txt` | the Python packages and their versions |
| `CITATION.cff`, `LICENSE` | how to cite the software, and its licence |
| `test_emt_to_qiskit.py` | tests: the test case, 200 random circuits, a control with a wrong resistor, 16 circuits or lines that have to be refused, a typed session |
| `test_linking.py` | tests of the linking: the examples and 60 random circuits against the nodal method, a control with exchanged data, entries that have to be refused, runs with shots, with a gate error, and in one long circuit |
| `test_emt_to_qiskit_gradio.py` | tests of the interface without a browser: save, load, run, link, entries and files that have to be refused, every exercise, and the restoring of the originals |

Tested with Python 3.13.11 and the versions in `requirements.txt`. The saved notebook was run with them too. The script and the linking were also tested with Python 3.14.10, numpy 2.4.4, qiskit 2.5.2 and qiskit-aer 0.18.4.

## How to cite

A. Chancé, *From a small electrical circuit to Qiskit code*, version 1.1.0, Zenodo, 2027, https://doi.org/10.5281/zenodo.25876854

The rules, and runs of such circuits on a quantum processor, are in the paper:

A. Chancé, *Where a surge turns into heat: electromagnetic transients on a quantum processor, one packet of energy at a time*, Zenodo, 2027, https://doi.org/10.5281/zenodo.25851659

## Licence

Copyright (c) 2026 Alain Chancé. MIT License, see the file `LICENSE`. The Qiskit programs that the script writes may be used, changed and passed on freely, without any condition.
