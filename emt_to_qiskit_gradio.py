"""Gradio interface of emt_to_qiskit.py: load a saved configuration, check it, run it in the simulator, save it.

    python emt_to_qiskit_gradio.py            then open the address it prints, http://127.0.0.1:7860

A configuration is a Json file in the folder "configurations": the netlist, the time step, the number of steps and shots, the scale of the figure.
The page is served on this computer only. Nothing is sent to a quantum processor. A laptop solves such circuits much faster with a classical program.

Copyright (c) 2026 Alain Chancé. MIT License, see the file LICENSE."""
import glob, json, os, re, time
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")                      # no usage statistics to the makers of Gradio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from qiskit import QuantumCircuit
import emt_to_qiskit as emt
import linking
import notebook_figures as fig

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "configurations")
ORIGINALS = os.path.join(HERE, "original_configurations")                       # never written by this program
SCALES = [("own scale for each resistor", "own"), ("one scale for all", "same"), ("one logarithmic scale", "log")]
BEFORE = "Heat in every step. Grey: nodal method. **The quantum circuit has not run yet: click \"Save configuration and run\" to add its shots in blue.**"
AFTER = "Heat in every step. Grey: nodal method. Blue: shots of the quantum circuit, with an error bar of one standard error"
LINK_FIRST = "Not run yet for this circuit."
NO_HEAT = "This circuit has no resistor, so there is no heat to show."
DEFAULT = {"netlist": [], "time_step": "auto", "steps": 20, "shots": 20000, "scale": "own"}


# ---------------------------------------------------------------- configurations

def saved():
    return sorted(os.path.basename(f) for f in glob.glob(os.path.join(FOLDER, "*.json")))


def path_of(name):
    name = re.sub(r"\.json$", "", (name or "").strip())
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name): raise emt.Refused("Please give the configuration a name made of letters, digits, - and _.")
    return os.path.join(FOLDER, name + ".json")


def checked(netlist, time_step, steps, shots, scale):
    """a configuration with valid entries, or Refused with the reason"""
    step = str(time_step).strip() or "auto"
    if step != "auto": emt.positive(step)
    for value, name, lo, hi in ((steps, "steps", 1, emt.MAX_STEPS), (shots, "shots", 100, 1000000)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value) or not lo <= value <= hi:
            raise emt.Refused("The number of %s has to be a whole number from %d to %d." % (name, lo, hi))
    if scale not in dict(SCALES).values(): raise emt.Refused("The scale has to be own, same or log.")
    lines = netlist.splitlines() if isinstance(netlist, str) else list(netlist)
    return {"netlist": [x.rstrip() for x in lines if x.strip()], "time_step": step, "steps": int(steps), "shots": int(shots), "scale": scale}


def read_configuration(name):
    try:
        with open(path_of(name), encoding="utf-8") as f: c = json.load(f)
    except FileNotFoundError: raise emt.Refused("There is no configuration named %s." % name)
    except ValueError: raise emt.Refused("%s is not a valid Json file." % name)
    if not isinstance(c, dict) or not isinstance(c.get("netlist"), list) or not all(isinstance(x, str) for x in c["netlist"]):
        raise emt.Refused("%s holds no netlist." % name)
    c = {**DEFAULT, **c}
    return checked(*(c[k] for k in DEFAULT))


def write_configuration(name, c):
    path = path_of(name);  there = os.path.exists(path)
    os.makedirs(FOLDER, exist_ok=True)
    with open(path + ".new", "w", encoding="utf-8") as f: json.dump(c, f, indent=2)
    os.replace(path + ".new", path)
    return "Configuration %s: configurations/%s" % ("saved over the earlier one" if there else "saved", os.path.basename(path))


def content(path):
    """what a file holds, or None if it is not there"""
    if not os.path.exists(path): return None
    with open(path, encoding="utf-8") as f: return f.read()


def not_original():
    """names of the original configurations that were changed or deleted"""
    names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(ORIGINALS, "*.json")))
    return [n for n in names if content(os.path.join(FOLDER, n)) != content(os.path.join(ORIGINALS, n))]


def restore_originals():
    names = not_original()
    os.makedirs(FOLDER, exist_ok=True)
    for n in names:
        with open(os.path.join(FOLDER, n + ".new"), "w", encoding="utf-8") as f: f.write(content(os.path.join(ORIGINALS, n)))
        os.replace(os.path.join(FOLDER, n + ".new"), os.path.join(FOLDER, n))
    return names


# ---------------------------------------------------------------- what the page shows

def energy_table(net, exact, shots, heat=None, stored=None):
    """where the energy is after the last step; before a run the columns of the shots are empty"""
    rows = [("heat in " + r, sum(heat[r]) if heat else None, sum(exact[r])) for r in exact]
    rows.append(("still stored", stored, max(0, 1 - sum(r[2] for r in rows))))
    def share(k):
        p = k / shots
        return "%.2f ± %.2f" % (100 * p, 100 * (p * (1 - p) / shots) ** .5)
    return [[name, "" if k is None else k, "" if k is None else share(k), "%.2f" % (100 * p), "%.4g" % (p * net.energy)] for name, k, p in rows]


def prepare(c):
    """everything that needs no shots: values for the outputs, the written program, a text"""
    net = emt.Network(emt.read_netlist("\n".join(c["netlist"])))
    h = emt.suggest_step(net) if c["time_step"] == "auto" else emt.positive(c["time_step"])
    N = c["steps"];  gap = emt.step_error(net, h, N)
    exact = net.nodal(h, N) / net.energy;  plan = emt.plan_step(net, h)
    program = emt.write_program(net, h, N, c["shots"], plan, exact)
    a, b = emt.check_program(program, net, h, N, exact)
    if max(a, b) > 1e-9: raise RuntimeError("The written program does not follow the circuit (%.0e, %.0e). This is an error of the script." % (a, b))
    space = {"__name__": "written"}
    exec(compile(program, "written", "exec"), space)
    one = QuantumCircuit(net.m);  space["time_step"](one)
    gates = one.draw("mpl", fold=16, scale=.7);  plt.close(gates)
    text = "%d qubits. %d steps of %s%s, %s in all.\n" % (net.m, N, emt.nice(h, "s"), " (proposed)" if c["time_step"] == "auto" else "", emt.nice(N * h, "s"))
    text += "Time step: %s. With steps 32 times shorter the heat of a resistor changes by at most %.2g points of 100.\n" % ("too long to follow the circuit well" if gap > 1 else "short enough", gap)
    text += "10 steps take %d two-qubit gates (CZ) with two-qubit depth %d, if every qubit is connected to every other.\n" % emt.gates(program)
    text += "Checked: the heat of every step equals that of the nodal method within %.0e of the energy." % max(b, 1e-16)
    data = {"heat": None, "exact": space["EXACT"], "shots": c["shots"]}
    shown = {result: data, heat_plot: draw(data, c["scale"]), heat_note: BEFORE if net.resistors else NO_HEAT, shares: energy_table(net, space["EXACT"], c["shots"]),
             network: fig.draw_network(net, show=False), mapping: [list(r) for r in emt.mapping(net)], step_plot: fig.draw_time_step(net, h, N, show=False) if net.resistors else None,
             matrix: fig.draw_matrix(net.step_matrix(h)[0], [j["name"] for j in net.qubits], show=False), gate_plot: gates, code: program}
    return net, space, shown, text


def empty(message):
    """the message, and no figures that belong to another circuit"""
    return {status: message, network: None, mapping: None, step_plot: None, matrix: None, gate_plot: None, code: None, heat_plot: None, heat_note: "", shares: None, result: None,
            link_note: LINK_FIRST, link_plot: None, link_table: None}


def guarded(message, f):
    try: return f()
    except emt.Refused as e: return empty(message + str(e))
    except Exception as e: return empty("Error: %s: %s" % (type(e).__name__, e))


def check(netlist, time_step, steps, shots, scale):
    def f():
        _, _, shown, text = prepare(checked(netlist, time_step, steps, shots, scale))
        return {**empty("The circuit can be translated. No shots yet.\n" + text), **shown}
    return guarded("This circuit or one of the settings cannot be used. ", f)


def load(name):
    try: c = read_configuration(name)
    except emt.Refused as e: return empty(str(e))
    fields = {UI["netlist"]: "\n".join(c["netlist"]), UI["time_step"]: c["time_step"], UI["steps"]: c["steps"], UI["shots"]: c["shots"], UI["scale"]: c["scale"]}
    out = check(*(c[k] if k != "netlist" else "\n".join(c[k]) for k in DEFAULT))
    out[status] = "Configuration loaded: configurations/%s\n" % os.path.basename(path_of(name)) + out[status]
    return {**out, **fields}


def first_page():
    """when the page opens: the list of the saved configurations, and the test case if it is there"""
    names = saved();  first = "fig4.json" if "fig4.json" in names else names[0] if names else None
    out = load(first) if first else {status: "No configuration saved yet. Type a netlist, or load one later."}
    return {**out, UI["name"]: gr.update(choices=names, value=first)}


def save_and_run(name, simulate, netlist, time_step, steps, shots, scale):
    def f():
        c = checked(netlist, time_step, steps, shots, scale)
        path_of(name)
        net, space, shown, text = prepare(c)                                    # a circuit that cannot be translated is not saved
        first = write_configuration(name, c)
        names = gr.update(choices=saved(), value=os.path.basename(path_of(name)))
        if not simulate: return {**empty(first + "\nNo shots: \"Run simulation\" is not ticked.\n" + text), **shown, UI["name"]: names}
        t = time.time()
        heat, stored, valid = space["run"]()
        data = {"heat": heat, "exact": space["EXACT"], "shots": c["shots"]}
        first += "\nSimulated: %d shots in %.0f s. Shots with exactly one event: %d of %d.\n" % (c["shots"], time.time() - t, valid, c["shots"])
        return {**empty(first + text), **shown, shares: energy_table(net, space["EXACT"], c["shots"], heat, stored), result: data, heat_plot: draw(data, scale),
                heat_note: AFTER if net.resistors else NO_HEAT, UI["name"]: names}
    return guarded("Nothing was saved or run. ", f)


def link_blocks(block, times, shots, gate_error, compare, netlist, time_step):
    """the tab Linking short runs: one block measured, then applied many times; on request the same surge in one long circuit. Nothing is saved"""
    def f():
        for value, name in ((block, "steps of a block"), (times, "applications"), (shots, "shots")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value): raise emt.Refused("The number of %s has to be a whole number." % name)
        if shots > 100000: raise emt.Refused("Use at most 100,000 shots for every circuit.")
        if isinstance(gate_error, bool) or not isinstance(gate_error, (int, float)): raise emt.Refused("The gate error has to be a number.")
        if (gate_error or compare) and shots > 5000: raise emt.Refused("With a gate error or a comparison use at most 5,000 shots for every circuit; it would take too long.")
        net = emt.Network(emt.read_netlist(netlist));  h = emt.suggest_step(net) if str(time_step).strip() in ("", "auto") else emt.positive(str(time_step))
        t = time.time();  r = linking.linked(net, h, int(block), int(times), int(shots), gate_error=gate_error, compare=bool(compare));  one = r["one"]
        note = "**%d steps, %s, from %d circuit%s of %d steps.** A block takes up to about %d two-qubit gates (CZ) with two-qubit depth %d, if every qubit is connected to every other. Simulated in %.0f s." % (
            r["T"] * r["times"], emt.nice(r["T"] * r["times"] * h, "s"), r["circuits"], "s" * (r["circuits"] > 1), r["T"], r["gates"], r["depth"], time.time() - t)
        rows = [("heat in " + n, r["heat"][-1, k], r["heat_error"][-1, k], r["exact_heat"][-1, k]) for k, n in enumerate(r["resistors"])] + [("still stored", r["stored"][-1], r["stored_error"][-1], r["exact_stored"][-1])]
        if gate_error: note += " Gate error %g %%; shots with exactly one event: %.0f %%." % (gate_error, 100 * r["valid"])
        table = [[n, "%.2f ± %.2f" % (100 * v, 100 * s), "%.2f" % (100 * x), ""] for n, v, s, x in rows]
        if one:
            note += "\n\n**The same surge in one circuit of %d steps:** %d shots, %.0f %% of them with exactly one event, about %d two-qubit gates with depth %d. Energy in the wrong place: %.2f %% in one circuit, %.2f %% with linked blocks." % (
                r["T"] * r["times"], one["shots"], 100 * one["valid"], one["gates"], one["depth"], 100 * one["distance"], 100 * r["distance"])
            for row, v, s in zip(table, [*one["heat"][-1], one["stored"]], [*one["heat_error"][-1], one["stored_error"]]): row[3] = "%.2f ± %.2f" % (100 * v, 100 * s)
        return {link_note: note, link_plot: fig.draw_linked(r, show=False), link_table: table}
    try: return f()
    except emt.Refused as e: return {link_note: "This cannot be run. " + str(e), link_plot: None, link_table: None}
    except Exception as e: return {link_note: "Error: %s: %s" % (type(e).__name__, e), link_plot: None, link_table: None}


def ask_restore():
    """the question before anything is written over"""
    names = not_original()
    if not names: return {question: gr.update(visible=False), status: "All original configurations are as they were. Nothing to restore."}
    return {question: gr.update(visible=True), question_text: "**Restore %s?** What you saved under %s will be lost. Configurations under other names stay." % (", ".join(names), "this name" if len(names) == 1 else "these names")}


def restore(name):
    names = restore_originals()
    out = load(name) if name in names else {}                                   # the page shows what the file holds
    text = "Restored: %s." % ", ".join(names) if names else "Nothing to restore."
    if out: out[status] = text + "\n" + out[status]
    return {status: text, **out, question: gr.update(visible=False), UI["name"]: gr.update(choices=saved(), value=name)}


def draw(data, scale):
    """the nodal method, and the shots of the last run if there are any; another scale needs no new shots"""
    return fig.draw_heat(data["heat"], data["exact"], data["shots"], scale, show=False) if data and data["exact"] else None


# ---------------------------------------------------------------- the page

PAPER, ORCID = "10.5281/zenodo.25851659", "https://orcid.org/0009-0004-3619-2267"
ICON = """<svg viewBox="0 0 256 256" width="18" height="18" role="img" aria-label="ORCID"><path fill="#A6CE39" d="M256,128c0,70.7-57.3,128-128,128C57.3,256,0,198.7,0,128C0,57.3,57.3,0,128,0C198.7,0,256,57.3,256,128z"/>
<path fill="#fff" d="M86.3,186.2H70.9V79.1h15.4v48.4V186.2z"/><path fill="#fff" d="M108.9,79.1h41.6c39.6,0,57,28.3,57,53.6c0,27.5-21.5,53.6-56.8,53.6h-41.8V79.1z M124.3,172.4h24.5c34.9,0,42.9-26.5,42.9-39.7c0-21.5-13.7-39.7-43.7-39.7h-23.7V172.4z"/>
<path fill="#fff" d="M88.7,56.8c0,5.5-4.5,10.1-10.1,10.1c-5.6,0-10.1-4.6-10.1-10.1c0-5.6,4.5-10.1,10.1-10.1C84.2,46.7,88.7,51.3,88.7,56.8z"/></svg>"""
LINK = '<a href="%s" target="_blank" rel="noopener">%s</a>'
NOTICE = """<div style="text-align:center; line-height:1.9; border-top:1px solid var(--border-color-primary); padding-top:12px">
<b>From a small electrical circuit to Qiskit code</b>, version %s, released %s<br>
Copyright © 2026 Alain Chancé &nbsp;·&nbsp; %s<br>
Author: Alain Chancé, MOLKET SAS
<a href="%s" target="_blank" rel="noopener" title="ORCID record of Alain Chancé" style="display:inline-flex; align-items:center; gap:6px; margin-left:6px; padding:1px 10px; border:1px solid var(--border-color-primary); border-radius:14px; text-decoration:none">%s %s</a><br>
This software: %s &nbsp;·&nbsp; the paper with the rules: %s</div>""" % (
    emt.VERSION, emt.RELEASED, LINK % ("https://opensource.org/license/mit", "MIT License"), ORCID, ICON, ORCID,
    LINK % ("https://doi.org/" + emt.DOI, emt.DOI), LINK % ("https://doi.org/" + PAPER, PAPER))

UI = {}
with gr.Blocks(title="From an electrical circuit to Qiskit code") as demo:
    gr.Markdown("## From a small electrical circuit to Qiskit code\nThe rules are those of Table 1 in [Where a surge turns into heat](https://doi.org/10.5281/zenodo.25851659). For teaching, simulator only. "
                "A laptop solves such circuits much faster with a classical program, and no quantum advantage is claimed.")
    with gr.Row(equal_height=True):
        UI["name"] = gr.Dropdown(label="Configuration (Json file): choose one, or type a new name to save under", choices=saved(), allow_custom_value=True, scale=3)
        load_btn = gr.Button("Load configuration", scale=1)
        restore_btn = gr.Button("Restore the originals", scale=1)
    with gr.Group(visible=False) as question:
        question_text = gr.Markdown(container=True)
        with gr.Row():
            yes_btn = gr.Button("Yes, restore them", variant="primary")
            no_btn = gr.Button("No, keep mine")
    with gr.Row():
        with gr.Column(scale=1):
            UI["netlist"] = gr.Textbox(label="Netlist: kind (R, L, C, V), first node, second node, value; for C also the voltage at the start", lines=14, max_lines=24, placeholder="R 2 3 0.05\nL 2 1 4.5m\nC 0 1 12m\nV 0 6 5")
            with gr.Row():
                UI["time_step"] = gr.Textbox(label="Time step in s, or auto", value="auto")
                UI["steps"] = gr.Number(label="Number of steps (1 to %d)" % emt.MAX_STEPS, value=20, precision=0)
                UI["shots"] = gr.Number(label="Number of shots (100 to 1,000,000)", value=20000, precision=0)
            with gr.Row():
                check_btn = gr.Button("Check the circuit")
                run_btn = gr.Button("Save configuration and run", variant="primary")
            simulate = gr.Checkbox(label="Run simulation (without the tick the configuration is only saved)", value=True)
        with gr.Column(scale=1):
            status = gr.Textbox(label="Status", lines=6, max_lines=12)
            gr.Markdown("The circuit")
            network = gr.Plot(show_label=False)
    with gr.Tabs():
        with gr.Tab("Heat"):
            UI["scale"] = gr.Radio(label="Scale of the figure (needs no new run)", choices=SCALES, value="own")
            heat_note = gr.Markdown()
            heat_plot = gr.Plot(show_label=False)
            shares = gr.Dataframe(label="Where the energy is after the last step", headers=["part", "shots", "shots, %", "nodal method, %", "in joule"], interactive=False)
        with gr.Tab("Which part becomes which qubit"):
            mapping = gr.Dataframe(label="Mapping", headers=["part of the circuit", "qubit", "what it does"], interactive=False, wrap=True)
        with gr.Tab("Time step"):
            gr.Markdown("Heat so far, nodal method: chosen step and a step 32 times shorter")
            step_plot = gr.Plot(show_label=False)
        with gr.Tab("One step as a matrix"):
            gr.Markdown("From the arriving to the leaving waves; the squares of a column are the shares of the energy")
            matrix = gr.Plot(show_label=False)
        with gr.Tab("One step as gates"):
            gr.Markdown("Rotations between two qubits and Z gates")
            gate_plot = gr.Plot(show_label=False)
        with gr.Tab("Linking short runs"):
            gr.Markdown("One block of time steps is measured with several inputs, and the laptop applies it again and again: a long surge from short circuits. The voltages come with their signs. "
                        "The whole state passes through the laptop at every link, so this can bring no quantum advantage.")
            with gr.Row():
                block = gr.Number(label="Steps of a block (1 to %d)" % linking.MAX_BLOCK, value=10, precision=0)
                times = gr.Number(label="Number of applications (1 to %d)" % linking.MAX_TIMES, value=10, precision=0)
                block_shots = gr.Number(label="Shots of every circuit (100 to 100,000)", value=5000, precision=0)
            with gr.Row():
                gate_error = gr.Number(label="Gate error, %% (0 to %g)" % linking.MAX_ERROR, value=0, info="0: no noise. 0.2: about that of good qubits of a present processor")
                compare = gr.Checkbox(label="Compare with one long circuit", value=False, info="with as many shots as all circuits of the block; at most %d steps in all" % linking.MAX_LONG)
                link_btn = gr.Button("Measure the block and link", variant="primary")
            link_note = gr.Markdown(LINK_FIRST)
            link_plot = gr.Plot(show_label=False)
            link_table = gr.Dataframe(label="Where the energy is at the end", headers=["part", "linked blocks, %", "exact, %", "one long circuit, %"], interactive=False)
        with gr.Tab("Qiskit program"):
            code = gr.Code(label="This program runs on its own", language="python", interactive=False, max_lines=40)
    gr.HTML(NOTICE)
    result = gr.State()

    settings = [UI[k] for k in DEFAULT]
    shown_all = [status, network, mapping, step_plot, matrix, gate_plot, code, heat_plot, heat_note, shares, result, link_note, link_plot, link_table]
    load_btn.click(load, UI["name"], shown_all + settings)
    restore_btn.click(ask_restore, None, [question, question_text, status])
    yes_btn.click(restore, UI["name"], [question, UI["name"]] + shown_all + settings)
    no_btn.click(lambda: gr.update(visible=False), None, question)
    check_btn.click(check, settings, shown_all)
    run_btn.click(save_and_run, [UI["name"], simulate] + settings, shown_all + [UI["name"]])
    link_btn.click(link_blocks, [block, times, block_shots, gate_error, compare, UI["netlist"], UI["time_step"]], [link_note, link_plot, link_table])
    UI["scale"].input(draw, [result, UI["scale"]], heat_plot)
    demo.load(first_page, None, shown_all + settings + [UI["name"]])

THEME = gr.themes.Default(font=["system-ui", "sans-serif"])                     # the fonts of the computer; the usual ones would come from the web

if __name__ == "__main__":
    demo.launch(theme=THEME)
