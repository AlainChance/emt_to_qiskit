"""Tests of the Gradio interface without a browser: python test_emt_to_qiskit_gradio.py"""
import json, os, tempfile
import emt_to_qiskit_gradio as g

FIG4 = "\n".join(g.read_configuration("fig4")["netlist"])
EXERCISES = {n: g.read_configuration(n) for n in g.saved() if n.startswith("exercise_")}
g.FOLDER = tempfile.mkdtemp()                                                   # the saved configurations stay untouched

# version, date and DOI are the same on the page, in the citation file and in the README
with open(os.path.join(g.HERE, "CITATION.cff"), encoding="utf-8") as f: cff = f.read()
with open(os.path.join(g.HERE, "README.md"), encoding="utf-8") as f: readme = f.read()
assert 'version: "%s"' % g.emt.VERSION in cff and 'doi: "%s"' % g.emt.DOI in cff and g.ORCID in cff
assert "Version %s, %s, https://doi.org/%s" % (g.emt.VERSION, g.emt.RELEASED, g.emt.DOI) in readme
assert all(x in g.NOTICE for x in (g.emt.VERSION, g.emt.RELEASED, g.emt.DOI, g.PAPER, g.ORCID, "MIT License", "Copyright"))
RC = "R 1 0 2\nC 1 0 10u 5"

# save and run, then load: the same configuration, the same circuit
out = g.save_and_run("my-rc", True, RC, "auto", 20, 2000, "log")
assert g.saved() == ["my-rc.json"] and out[g.heat_plot] is not None and out[g.code].startswith('"""'), out[g.status]
assert sum(r[1] for r in out[g.shares]) == 2000
again = g.load("my-rc.json")
assert [again[g.UI[k]] for k in g.DEFAULT] == [RC, "auto", 20, 2000, "log"] and again[g.code] == out[g.code]

# before a run: the nodal method and the note, no shots; after a run: both
assert again[g.heat_plot] is not None and again[g.heat_note] == g.BEFORE and again[g.result]["heat"] is None and all(r[1] == r[2] == "" for r in again[g.shares])
assert out[g.heat_note] == g.AFTER and [r[3:] for r in again[g.shares]] == [r[3:] for r in out[g.shares]]
blue = lambda f: sum(line.get_color() == g.fig.BLUE for ax in f.axes for line in ax.lines)
for scale in ("own", "same", "log"): assert blue(g.draw(again[g.result], scale)) == 0 and blue(g.draw(out[g.result], scale)) == 1

# saved without a run, then saved over
assert "No shots" in g.save_and_run("fig4", False, FIG4, "1m", 20, 20000, "own")[g.status]
assert "over the earlier one" in g.save_and_run("fig4.json", False, FIG4, "1m", 10, 20000, "own")[g.status] and g.read_configuration("fig4")["steps"] == 10

# refused with a reason, and nothing is saved
before = g.saved()
for name, netlist, step, steps, shots in (("", RC, "auto", 20, 2000), ("../up", RC, "auto", 20, 2000), ("a", "", "auto", 20, 2000), ("a", "Q 1 0 2", "auto", 20, 2000), ("a", RC, "-1", 20, 2000),
                                          ("a", RC, "soon", 20, 2000), ("a", RC, "auto", 0, 2000), ("a", RC, "auto", 501, 2000), ("a", RC, "auto", None, 2000), ("a", RC, "auto", 20, 5)):
    out = g.save_and_run(name, True, netlist, step, steps, shots, "own")
    assert out[g.status].startswith("Nothing was saved or run. ") and "Error" not in out[g.status] and out[g.code] is None, out[g.status]
    print("refused:", out[g.status][26:].splitlines()[0])
assert g.saved() == before

# files that are no configuration
for name, text in (("broken", "{"), ("list", "[1]"), ("other", '{"atom": []}'), ("steps", json.dumps({"netlist": RC.splitlines(), "steps": "many"}))):
    with open(os.path.join(g.FOLDER, name + ".json"), "w") as f: f.write(text)
    out = g.load(name);  assert out[g.code] is None and g.UI["netlist"] not in out;  print("not loaded:", out[g.status])
assert "no configuration" in g.load("missing")[g.status]

# restore the originals: a changed one and a deleted one come back, a configuration under its own name stays
g.FOLDER = tempfile.mkdtemp()
total = g.restore_originals();  assert len(total) == len(g.saved()) >= 15 and not g.not_original()
g.save_and_run("fig4", False, FIG4, "2m", 5, 500, "log");  g.save_and_run("mine", False, RC, "auto", 7, 700, "same");  os.remove(os.path.join(g.FOLDER, "rc.json"))
assert g.not_original() == ["fig4.json", "rc.json"] and "fig4.json, rc.json" in g.ask_restore()[g.question_text]
out = g.restore("fig4.json")
assert out[g.UI["steps"]] == 20 and out[g.UI["time_step"]] == "1m" and "Restored: fig4.json, rc.json." in out[g.status] and not g.not_original()
assert g.read_configuration("mine")["steps"] == 7 and "Nothing to restore" in g.ask_restore()[g.status]
g.save_and_run("rc", False, RC, "auto", 7, 700, "same");  out = g.restore("mine.json")
assert g.UI["steps"] not in out and "Restored: rc.json." == out[g.status]                    # the page keeps the entries of another configuration
print("originals restored:", len(total))

# linking: a surge of 100 steps; entries that are refused; the result goes when another circuit is loaded
out = g.link_blocks(10, 10, 2000, 0, False, "\n".join(g.read_configuration("rlc")["netlist"]), "auto")
assert out[g.link_plot] is not None and "100 steps" in out[g.link_note] and "6 circuits" in out[g.link_note] and len(out[g.link_table]) == 2, out[g.link_note]
print("linked:", out[g.link_note])
for entries in ((0, 10, 2000, 0, False), (10, None, 2000, 0, False), (10, 10, 5, 0, False), (10, 1.5, 2000, 0, False), (10, 10, 10 ** 6, 0, False), (10, 4, 1000, None, False), (10, 4, 1000, 9, False), (10, 4, 10000, .2, False), (20, 10, 1000, 0, True)):
    out = g.link_blocks(*entries, RC, "auto");  assert out[g.link_plot] is None and out[g.link_note].startswith("This cannot be run. "), out[g.link_note]
out = g.link_blocks(10, 2, 1000, .2, True, "\n".join(g.read_configuration("rlc")["netlist"]), "auto")
assert "one circuit of 20 steps" in out[g.link_note] and "Gate error 0.2 %" in out[g.link_note] and all(r[3] for r in out[g.link_table]), out[g.link_note]
print("compared:", out[g.link_note].replace("\n", " "))
assert "resistor" in g.link_blocks(10, 10, 2000, 0, False, "C 1 0 1u 5\nL 1 0 1m", "auto")[g.link_note] and g.load("rlc.json")[g.link_note] == g.LINK_FIRST

# the exercises of the notebook: each one loads, runs and agrees with the nodal method; the sixth is refused, as it should be
assert {n.split("_")[1] for n in EXERCISES} == set("123456789")
for name, c in EXERCISES.items():
    g.write_configuration(name, c)
    out, refused = g.load(name), name.startswith("exercise_6")
    assert ("cannot be used" in out[g.status]) == refused and out[g.UI["netlist"]].startswith("# Exercise " + name.split("_")[1]), out[g.status]
    out = g.save_and_run(name, True, "\n".join(c["netlist"]), *(c[k] for k in list(g.DEFAULT)[1:]))
    assert (out[g.heat_plot] is None) == refused, out[g.status]
    if refused: print(name, "|", out[g.status]);  continue
    for part, k, shots, nodal, joule in out[g.shares]:
        p = float(nodal) / 100;  assert abs(k / c["shots"] - p) < 5 * (p * (1 - p) / c["shots"]) ** .5 + 2 / c["shots"] + 1e-4, (name, part, shots, nodal)
    print(name, "|", out[g.status].splitlines()[1], "|", "; ".join("%s %s (%s)" % (r[0], r[2], r[3]) for r in out[g.shares]))
print("all tests passed")
