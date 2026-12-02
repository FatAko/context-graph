"""What recorded results allow, recomputed beside them.

A recorded result stays as it is. Where something that was added to the
measures later follows from what a record contains - its shares, its counts and
the world it was measured on - it is computed here and stored as
``<run>-derived.json``: the count and the denominator of every proportion, and
its 95 % interval.

What needs the graph itself is not derived. The strict count of false alarms
depends on which statement replaced which; a record only allows a floor for it.
``measure`` computes it exactly from the kept graph of a run.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .measure import NOISE_PROMPTS
from .records import read_json, write_json
from .stats import proportion
from .world import World

#: A recorded share was computed from a count; it has to come back as one.
_TOLERANCE = 1e-9
_OTHER_KINDS = ("fact", "chat", "offtopic")


def derivable(results: Path) -> list[str]:
    """Stems of the recorded results that carry no counts and intervals of their own."""
    stems = []
    for path in sorted(results.glob("*.json")):
        recorded = read_json(path)
        world_result = "world" in recorded and "placement" in recorded and "proportions" not in recorded
        if world_result or _is_phrasing(recorded):
            stems.append(path.stem)
    return stems


def _is_phrasing(recorded: dict) -> bool:
    """The record of the phrasing set as it was first kept: label -> half -> shares."""
    return bool(recorded) and all(isinstance(entry, dict) and "dev" in entry for entry in recorded.values())


def _count(share: float, of: int, what: str) -> int:
    count = round(share * of)
    if of <= 0 or abs(count / of - share) > _TOLERANCE:
        raise ValueError(f"{what}: {share} is not a share of {of} cases - the record and the world do not belong together")
    return count


def world_result(recorded: dict, world: World) -> dict:
    """Counts, denominators and intervals of a recorded truth or pipeline measurement."""
    roles = Counter(statement.role for statement in world.statements)
    wanted = roles["supersede"] + roles["contradict"]
    denominators = {
        "placement": recorded["nodes_created"],
        "placement_of_all": recorded["nodes_expected"],
        "extracted": len(world.statements),
        "node_correct": len(world.statements),
        "aspect_correct": len(world.statements),
        "value_correct": len(world.statements),
        "findings_detected": wanted,
        "supersessions_detected": roles["supersede"],
        "contradictions_detected": roles["contradict"],
        "duplicates_merged": roles["duplicate"],
        "questions": len(world.questions),
        "questions_by_value": len(world.questions),
        "work_orders": sum(len(order.expected) for order in world.work_orders),
        "noise_prompts_with_injection": len(NOISE_PROMPTS),
    }
    proportions = {name: proportion(_count(recorded[name], of, name), of) for name, of in denominators.items()}
    flagged, false = recorded["flagged"], recorded["false"]
    proportions["false_alarms"] = proportion(false, flagged)
    # A flag is right only on a planted contradiction (as a conflict) or a planted change
    # (as a replacement). At most that many of the flagged pairs can have been right.
    right_at_most = proportions["contradictions_detected"]["count"] + roles["supersede"]
    floor = proportion(max(false, flagged - right_at_most), flagged)
    floor["why"] = (
        "at least: the flagged pairs minus every pair that can have carried a flag of the right kind "
        "(the contradictions found in a conflict, and all planted changes). The exact count needs the graph."
    )
    return {"world": recorded["world"], "proportions": proportions, "false_alarms_strict_at_least": floor}


def phrasing_result(recorded: dict) -> dict:
    """Counts and intervals of the recorded phrasing shares, per kind of prompt.

    What was recorded is the activity estimate on its own: no graph was read and no rule
    injected. ``with_rules`` therefore means "taken for work, so that rules would be routed".
    """
    derived: dict = {
        "what": "the activity estimate alone - no graph was read, no rule was injected",
        "held_out_evaluations_recorded": sum("test" in halves for halves in recorded.values()),
    }
    for label, halves in recorded.items():
        derived[label] = {}
        for half, row in halves.items():
            right = {kind: _count(row[kind]["right"], row[kind]["prompts"], kind) if row[kind]["prompts"] else 0 for kind in ("work", "howto", *_OTHER_KINDS)}
            prompts = {kind: row[kind]["prompts"] for kind in right}
            routed = {kind: prompts[kind] - right[kind] for kind in _OTHER_KINDS}
            derived[label][half] = {
                "needing_rules_right": proportion(right["work"] + right["howto"], prompts["work"] + prompts["howto"]),
                "work_right": proportion(right["work"], prompts["work"]),
                "howto_right": proportion(right["howto"], prompts["howto"]),
                **{f"{kind}_with_rules": proportion(routed[kind], prompts[kind]) for kind in _OTHER_KINDS},
                "chat_and_offtopic_with_rules": proportion(routed["chat"] + routed["offtopic"], prompts["chat"] + prompts["offtopic"]),
                "others_with_rules": proportion(sum(routed.values()), sum(prompts[kind] for kind in _OTHER_KINDS)),
            }
    return derived


def derive(stem: str, results: Path, worlds: Path) -> dict:
    source = results / f"{stem}.json"
    recorded = read_json(source)
    derived = phrasing_result(recorded) if _is_phrasing(recorded) else world_result(recorded, World.load(worlds / f"{recorded['world']}.json"))
    origin = {"file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "by": "python -m cgeval derive"}
    return {"derived_from": origin, **derived}


def store(stem: str, results: Path, worlds: Path) -> int:
    """Write ``<stem>-derived.json``. A derivation is a function of the record: one that is
    there and says the same is fine, one that says something else is kept and reported."""
    derived = derive(stem, results, worlds)
    path = results / f"{stem}-derived.json"
    if not path.exists():
        write_json(path, derived)
        print(f"{path.name}: written")
        return 0
    if json.loads(json.dumps(derived)) == read_json(path):
        print(f"{path.name}: up to date")
        return 0
    print(f"{path.name}: exists and says something else; it is kept. Remove it yourself to derive it anew.")
    return 1
