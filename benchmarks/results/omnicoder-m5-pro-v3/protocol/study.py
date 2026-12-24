"""The frozen matrix, the round schedule and the manifests of the second study."""

from copy import deepcopy
from pathlib import Path
import sys

SERIES = Path(__file__).resolve().parents[1]
BASE = SERIES.parent / "omnicoder-m5-pro-v2"
for folder in (BASE / "parallel", BASE / "protocol", BASE.parents[1]):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

from shapes import PAIR, SCALE, cases_for  # noqa: E402
from tools.matrix import standard  # noqa: E402
from tools.metrics import require  # noqa: E402
from tools.validate import Bundle  # noqa: E402

ID = "m5-omnicoder-v3"
PARENT = "m5-omnicoder-v2"
ISSUE = "https://github.com/ddonofrio/lwie/issues/57"
STOCK_REV = "7b923e60af99239b876f33c192b736623ab573cf"
PAST_REV = "a8eb13d0255e0100f3be0251149dcc1d5dc3f376"
STUDIES = {
    "individual": ID,
    "served": ID + "-served",
    "pair": f"{ID}-parallel-{PAIR.capacity}",
    "scale": f"{ID}-scaling-{SCALE.capacity}",
}
# The same machine conditions for every engine: stock and v0.0.1 run again, with the current
# version at the control points.
AGAIN = "-again"
REPEATED = {k + AGAIN: STUDIES[k].replace(ID, ID + AGAIN) for k in ("individual", "pair", "scale")}
STOCK = "llama"
CANDIDATE = "lwie"
PAST = "lwie-v001"
SERVED = "lwie-served"
PLAIN = (CANDIDATE, PAST)
MTP = tuple(arm + "-mtp" for arm in PLAIN)
# v0.0.1 runs again at these points only. They check the machine against its published values.
CONTROLS = {
    "individual": ("code-10000-1024-x1", "code-100000-1024-x1"),
    "pair": ("code-50000-1024-x2",),
    "scale": ("code-10000-1024-x8",),
}
CONTROL_LIMITS = {False: 0.03, True: 0.05}
ROUNDS = 2
REPEATED_ROUNDS = 1
SPARES = 2
VISITS = ("first", "reset")
REST_S = 5


def cases(study):
    """Case skeletons with the arms of this study and empty lanes."""
    again = study.endswith(AGAIN)
    name, study = {**STUDIES, **REPEATED}[study], study.removesuffix(AGAIN)
    if study in ("pair", "scale"):
        rows = cases_for(PAIR if study == "pair" else SCALE)
    else:
        rows = [c for c in standard() if c["concurrency"] == 1]
    if study == "served":
        rows = [c for c in rows if "sweep" in c["subsets"]]
    out = []
    for row in rows:
        arms = [STOCK, PAST, STOCK + "-mtp", PAST + "-mtp"] if again else [CANDIDATE, CANDIDATE + "-mtp"]
        if row["content_class"] != "code":
            arms = [arm for arm in arms if arm.endswith("-mtp")]
        elif study == "served":
            arms = [SERVED]
        elif row["case_id"] in CONTROLS[study]:
            bases = (STOCK, CANDIDATE, PAST) if again else PLAIN
            arms = [arm + mode for mode in ("", "-mtp") for arm in bases]
        out.append(dict(row, arms=list(arms), lanes=[], comparison_group=name))
    return out


def rotation(arms, iteration):
    """Mirror each round after the one before it, so drift falls on every arm alike."""
    return list(arms) if iteration % 2 else list(arms)[::-1]


def group(study, case):
    """The arms that share a round. The served arm joins the individual sweep."""
    members = [(study, arm) for arm in case["arms"]]
    if study == "individual" and "sweep" in case["subsets"]:
        members.append(("served", SERVED))
    return members


def groups(again=False):
    return [(study, case["case_id"], group(study, case))
            for study in (REPEATED if again else ("individual", "pair", "scale")) for case in cases(study)]


def rounds_of(again):
    return REPEATED_ROUNDS if again else ROUNDS


def event(study, case_id, arm, iteration, order):
    index = [c["case_id"] for c in cases(study)].index(case_id)
    pair = f"case{index}-measure-{iteration}"
    return dict(case_id=case_id, phase="measure", iteration=iteration, order=order,
                engine=arm, trial_id=f"{pair}-{order}", pair_id=pair, warmup=False)


def round_events(iteration, only=None, again=False):
    """One complete round. `only` limits a replacement round to the named cases."""
    for index, (study, case_id, members) in enumerate(groups(again)):
        if only is not None and (study, case_id) not in only:
            continue
        for order, (owner, arm) in enumerate(rotation(members, iteration + again * index), 1):
            yield owner, event(owner, case_id, arm, iteration, order)


def study_events(study):
    again = study in REPEATED
    return {e["trial_id"]: e for i in range(1, rounds_of(again) + SPARES + 1)
            for owner, e in round_events(i, again=again) if owner == study}


class Study(Bundle):
    """A frozen experiment that follows this schedule in place of the standard one."""

    def __init__(self, root):
        super().__init__(root)
        names = {v: k for k, v in {**STUDIES, **REPEATED}.items()}
        require(self.m["experiment_id"] in names, "Experiment of this study")
        self.key = names[self.m["experiment_id"]]
        plan = [(c["case_id"], c["arms"]) for c in cases(self.key)]
        require([(c["case_id"], c["arms"]) for c in self.m["cases"]] == plan,
                "Complete planned matrix")
        self.events = study_events(self.key)


def manifest(study, base, builds, lanes, hardware, created_at):
    """Derive a manifest from the published one. `builds` pins this study's arms."""
    m = deepcopy(base)
    served = study == "served"
    rows = cases(study)
    names = [SERVED] if served else list(PLAIN + MTP)
    require(set(names) <= builds.keys(), "One pinned build per arm")
    # The stock entry names the published reference. No case launches it.
    engines = {STOCK: dict(base["engines"][STOCK], unsupported={}),
               **{k: dict(builds[k], unsupported={}) for k in names}}
    require(engines[STOCK]["commit"] == STOCK_REV
            and (served or engines[PAST]["commit"] == engines[PAST + "-mtp"]["commit"] == PAST_REV),
            "Pinned controls")
    for row in rows:
        row["lanes"] = [lanes[study, f"{row['content_class']}-{row['input_tokens']}-lane{i + 1}"]
                        for i in range(row["concurrency"])]
    m.update(
        experiment_id=STUDIES[study], parent=PARENT, created_at=created_at,
        hypothesis_id="OMNI-M5-03", baseline=STOCK,
        candidate=SERVED if served else CANDIDATE, review_link=ISSUE,
        objective="Measure the ordinary SDK load over the context sweep" if served else
        "Repeat the v0.0.1 study on the current version, with v0.0.1 control points in the same rounds",
        engines=engines, cases=rows,
    )
    m["hardware"].update(hardware)
    if served:
        m["configuration"].update(lookup=True, speculation="adaptive")
    p = m["protocol"]
    p.update(
        aa_blocks=1, repetitions=ROUNDS, warmups=1, default_check=None, rest_s=REST_S,
        timeout_s=3600,
        stopping_rule=f"Run {ROUNDS} complete rounds. Repeat a whole case, with all its arms, when a host rule excludes one of its processes or one ends without output, up to {SPARES} times. Report the first {ROUNDS} complete rounds. A divergent output completes its round and stays out of the performance values.",
        declared_differences=[
            "The stock values are the published ones of the v0.0.1 study. This schedule launches LWIE processes only.",
            "v0.0.1 runs at four control points. Its other values are the published ones.",
            "The fixed-depth arms propose four tokens per full step. The served arm chooses its depth and proposer.",
            "The fixed-depth and MTP-off arms read the model from a folder without a prediction head. The served arm reads it from a folder that holds one.",
            "Prefix reuse stays off in every arm, so the reset visit processes its whole prompt.",
            "Round 2 runs each case in the reverse order of round 1. The served arm runs inside the individual rounds.",
            "The schema minima name one A/A block and one warm-up. The schedule launches measured processes only.",
        ],
    )
    m["validation"].update(
        thresholds=f"Descriptive values from {ROUNDS} matched rounds. Both observations are reported.",
        reference="The stock greedy references published with the v0.0.1 study at the same capacity",
    )
    return m


def repeated(study, base, builds, lanes, created_at):
    """The manifest of a repeated study. Stock keeps the binaries and options of the v0.0.1 study."""
    m = manifest(study.removesuffix(AGAIN), base, builds, lanes, {}, created_at)
    lane = {l["fixture_id"]: l for c in m["cases"] for l in c["lanes"]}
    rows = cases(study)
    for row in rows:
        row["lanes"] = [lane[f"{row['content_class']}-{row['input_tokens']}-lane{i + 1}"]
                        for i in range(row["concurrency"])]
    stock = {k: dict(base["engines"][k], unsupported={}) for k in (STOCK, STOCK + "-mtp")}
    require({e["commit"] for e in stock.values()} == {STOCK_REV}, "Pinned stock builds")
    m.update(experiment_id=REPEATED[study], parent=STUDIES[study.removesuffix(AGAIN)], cases=rows,
             engines={**stock, **{k: m["engines"][k] for k in PLAIN + MTP}},
             objective="Measure stock llama.cpp and v0.0.1 again under the machine conditions of the current study")
    m["protocol"].update(
        repetitions=REPEATED_ROUNDS,
        stopping_rule=f"Run {REPEATED_ROUNDS} complete round. Repeat a whole case, with all its arms, when a host rule excludes one of its processes or one ends without output, up to {SPARES} times. A divergent output completes its round and stays out of the performance values.",
        declared_differences=[
            "Stock runs the binaries, libraries and options of the v0.0.1 study.",
            "The current version runs at the four control points. They check these conditions against its own rounds.",
            "The fixed-depth arms propose four tokens per full step.",
            "Every arm processes the whole prompt in both visits.",
            "Consecutive cases run their arms in opposite orders.",
            "The schema minima name one A/A block and one warm-up. The schedule launches measured processes only.",
        ])
    m["validation"]["thresholds"] = f"Descriptive values from {REPEATED_ROUNDS} round."
    return m


def process_count(again=False):
    return sum(1 for _ in round_events(1, again=again))
