"""Publication views preserve the complete frozen experiment and raw ledger."""

from copy import copy

from tools.metrics import require
from tools.validate import write

INDIVIDUAL = {1, 3, 4, 6, 8, 10, 11}
PARALLEL = {2, 5, 7}


def panels(spec):
    if spec["number"] in (10, 11):
        return [dict(spec, mode=None)]
    require(spec["number"] in INDIVIDUAL | PARALLEL, "Published figure number")
    views = []
    for mode, name in [(False, "off"), (True, "on")]:
        title = f"{spec['title']} · MTP {name}"
        if spec["number"] == 3:
            title += " vs. llama.cpp with MTP off"
        views.append(dict(spec, title=title, output=spec["output"] + "-mtp-" + name, mode=mode))
    return views


def select_mode(bundle, rows, spec):
    if spec["mode"] is None:
        return rows
    return [r for r in rows if bundle.m["engines"][r["engine"]]["mtp"] == spec["mode"]]


def published(bundle):
    view = copy(bundle)
    specs = [panel for s in bundle.figures["figures"] if s["number"] in INDIVIDUAL
             for panel in panels(s)]
    require({s["number"] for s in specs} == INDIVIDUAL, "Complete individual figure set")
    view.figures = dict(bundle.figures, figures=specs)
    return view


def render_panel(bundle, rows, spec, dest, child=None):
    from tools.plot import points, render

    chosen = select_mode(bundle, rows, spec)
    require(chosen and len({r["visit"] for r in chosen}) == 1, "One visit per chart")
    sources = {bundle.m["experiment_id"]: bundle}
    if child is not None:
        sources[child.m["experiment_id"]] = child
    group = [(sources[r["experiment_id"]], r) for r in chosen]
    require(all(b.sha == r["manifest_sha256"] for b, r in group), "Per-point manifest")
    data, gaps, labels = points(group, spec, "standard")
    if spec["subset"] == "mtp":
        require(len(gaps) == 2 and all(g.get("x") == "conversation" for g in gaps)
                and {r["x"] for r in data} == {"code", "prose"}, "Diagnostic scope")
        labels = [x for x in labels if x != "conversation"]
    else:
        require(data and not gaps, f"Review coverage for {spec['output']} before rendering")
    note = {"sweep": "n = 8 at 10K and 20K, n = 1 from 30K",
            "mtp": "n = 8 for code, n = 1 for prose"}.get(spec["subset"], "n = 1")
    labeled = dict(spec, axis=spec["axis"] + "  ·  Observed, " + note)
    render(labeled, bundle.figures["definitions"], bundle.figures["series_order"], dest,
           data, gaps, labels, False, "standard")
    write(dest / (spec["output"] + ".missing.json"),
          dict(status="observed", gaps=gaps, synthetic=False, samples=note,
               qualification="Descriptive values with matched inputs and verified outputs"))


def individual_charts(view, summary, out, child):
    require(view.sha == summary["manifest_sha256"] and not view.m["synthetic"],
            "Measured summary for this run")
    groups = {}
    for visit in view.p["visits"]:
        rows = [r for r in summary["results"] if r["visit"] == visit]
        for r in rows:
            groups[r["cohort"]] = [r["experiment_id"]]
        for spec in view.figures["figures"]:
            render_panel(view, rows, spec, out / visit, child)
    write(out / "cohorts.json", dict(protocol_change=True, groups=groups))
