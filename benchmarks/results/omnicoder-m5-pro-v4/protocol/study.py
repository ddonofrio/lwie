"""The matrix, the round schedule and the manifests of the side by side study."""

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

ID = "m5-omnicoder-v4"
PARENT = "m5-omnicoder-v3"
ISSUE = "https://github.com/ddonofrio/lwie/issues/210"
STOCK_REV = "7b923e60af99239b876f33c192b736623ab573cf"
STUDIES = {
    "individual": ID,
    "served": ID + "-served",
    "pair": f"{ID}-parallel-{PAIR.capacity}",
    "scale": f"{ID}-scaling-{SCALE.capacity}",
}
STOCK = "llama"
CANDIDATE = "lwie"
SERVED = "lwie-served"
PLAIN = (STOCK, CANDIDATE)
MTP = tuple(arm + "-mtp" for arm in PLAIN)
ROUNDS = 2
SPARES = 2
VISITS = ("first", "reset")


def cases(study):
    """Case skeletons with the arms of this study and empty lanes."""
    if study in ("pair", "scale"):
        rows = cases_for(PAIR if study == "pair" else SCALE)
    else:
        rows = [c for c in standard() if c["concurrency"] == 1]
    if study == "served":
        rows = [c for c in rows if "sweep" in c["subsets"]]
    out = []
    for row in rows:
        arms = [SERVED] if study == "served" else PLAIN + MTP if row["content_class"] == "code" else MTP
        out.append(dict(row, arms=list(arms), lanes=[], comparison_group=STUDIES[study]))
    return out


def group(study, case):
    """The arms that run next to each other. The served arm joins the individual sweep."""
    members = [(study, arm) for arm in case["arms"]]
    if study == "individual" and "sweep" in case["subsets"]:
        members.append(("served", SERVED))
    return members


def groups():
    return [(study, case["case_id"], group(study, case))
            for study in ("individual", "pair", "scale") for case in cases(study)]


def order(members, index, iteration):
    """Start each case with another arm. Even rounds mirror the odd ones."""
    shift = index % len(members)
    turned = members[shift:] + members[:shift]
    return turned if iteration % 2 else turned[::-1]


def attempts():
    """Every iteration that can run. A spare round keeps the parity, and so the order, of the one it replaces."""
    return range(1, ROUNDS * (1 + SPARES) + 1)


def event(study, case_id, arm, iteration, place):
    index = [c["case_id"] for c in cases(study)].index(case_id)
    pair = f"case{index}-measure-{iteration}"
    return dict(case_id=case_id, phase="measure", iteration=iteration, order=place,
                engine=arm, trial_id=f"{pair}-{place}", pair_id=pair, warmup=False)


def round_events(iteration, only=None):
    """One complete round. `only` limits a replacement round to the named cases."""
    for index, (study, case_id, members) in enumerate(groups()):
        if only is not None and (study, case_id) not in only:
            continue
        for place, (owner, arm) in enumerate(order(members, index, iteration), 1):
            yield owner, event(owner, case_id, arm, iteration, place)


def study_events(study):
    return {e["trial_id"]: e for i in attempts()
            for owner, e in round_events(i) if owner == study}


class Study(Bundle):
    """A frozen experiment that follows this schedule in place of the standard one."""

    def __init__(self, root):
        super().__init__(root)
        names = {v: k for k, v in STUDIES.items()}
        require(self.m["experiment_id"] in names, "Experiment of this study")
        self.key = names[self.m["experiment_id"]]
        plan = [(c["case_id"], c["arms"]) for c in cases(self.key)]
        require([(c["case_id"], c["arms"]) for c in self.m["cases"]] == plan,
                "Complete planned matrix")
        self.events = study_events(self.key)


def stock_builds(base):
    """The stock engine keeps the binaries, libraries and options that its first study pinned."""
    out = {k: dict(base["engines"][k], unsupported={}) for k in (STOCK, STOCK + "-mtp")}
    require({e["commit"] for e in out.values()} == {STOCK_REV}, "Pinned stock builds")
    return out


def manifest(study, base, builds, lanes, created_at):
    """Derive a manifest from the first one. `builds` pins the LWIE arms."""
    m = deepcopy(base)
    served = study == "served"
    rows = cases(study)
    names = [SERVED] if served else [CANDIDATE, CANDIDATE + "-mtp"]
    require(set(names) <= builds.keys(), "One pinned build per arm")
    engines = stock_builds(base)
    if served:
        # The stock entry names the reference of the outputs. No case launches it in this experiment.
        engines.pop(STOCK + "-mtp")
    engines.update({k: dict(builds[k], unsupported={}) for k in names})
    for row in rows:
        row["lanes"] = [lanes[study, f"{row['content_class']}-{row['input_tokens']}-lane{i + 1}"]
                        for i in range(row["concurrency"])]
    m.update(
        experiment_id=STUDIES[study], parent=PARENT, created_at=created_at,
        review_link=ISSUE, hypothesis_id="OMNI-M5-04", baseline=STOCK, candidate=SERVED if served else CANDIDATE,
        objective="Measure the ordinary SDK load beside both engines over the context sweep" if served else
        "Compare the current LWIE with stock llama.cpp, both measured side by side under one starting condition",
        engines=engines, cases=rows,
    )
    if served:
        m["configuration"].update(lookup=True, speculation="adaptive")
    m["protocol"].update(
        aa_blocks=1, repetitions=ROUNDS, warmups=1, default_check=None, rest_s=0, timeout_s=3600,
        stopping_rule=f"Run {ROUNDS} complete rounds. Repeat a whole case, with all its arms, when a rule excludes one of its processes or one ends without output, up to {SPARES} times per round and in the order of that round. Report the first complete run of each round. A divergent output completes its round and stays out of the performance values.",
        declared_differences=[
            "Both engines run side by side in every case. No value comes from an earlier study.",
            "Stock runs the binaries, libraries and options pinned in its first study.",
            "Every process starts from the condition in conditions.json. The second visit follows the first one without a pause.",
            "The fixed-depth arms propose four tokens per full step. The served arm chooses its depth and proposer.",
            "The LWIE arms with MTP off or a fixed depth read the model from a folder without a prediction head. The served arm reads it from a folder that holds one.",
            "Prefix reuse stays off in every arm, so the reset visit processes its whole prompt.",
            "Consecutive cases start with another arm. Round 2 reverses the order of round 1.",
            "The schema minima name one A/A block and one warm-up. The schedule launches measured processes only.",
        ],
    )
    m["protocol"]["exclusion_rules"]["conditions"] = "The process broke the measuring rule in conditions.json"
    m["validation"].update(
        thresholds=f"Descriptive values from {ROUNDS} matched rounds. Both observations are reported.",
        reference="The stock greedy references of the first study at the same capacity",
    )
    return m


def process_count():
    return sum(1 for _ in round_events(1))
