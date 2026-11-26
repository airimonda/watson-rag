"""Procedural filler prose for the scale corpus.

The sentences are built from templates and word lists (no copied text).  A `Prose` object
refuses any sentence that contains one of its `forbid` strings, so the gold answer of a file
can never appear by accident in the filler around it.
"""
import random

VOCAB = {
    "area": ["north dock", "south dock", "east gate", "rear loading bay", "cross-dock area",
             "main receiving door", "cold room annex", "returns cage", "overflow yard"],
    "vehicle": ["box truck", "flatbed", "reefer van", "tricycle courier", "articulated trailer",
                "pickup", "mini van", "container chassis"],
    "goods": ["canned goods", "bottled water", "cement bags", "garments", "electronics",
              "fresh produce", "spare parts", "stationery", "school supplies", "frozen fish",
              "packaging film", "paint drums"],
    "role": ["shift supervisor", "dock clerk", "forklift operator", "inventory controller",
             "safety officer", "dispatcher", "yard marshal", "quality inspector", "billing clerk"],
    "tool": ["handheld scanner", "pallet jack", "label printer", "tablet checklist",
             "weighing platform", "reach stacker", "barcode gun", "tally sheet"],
    "doc": ["delivery note", "gate pass", "packing list", "bill of lading", "release order",
            "damage report", "inspection tag", "route sheet"],
    "action": ["logged", "counted", "photographed", "weighed", "sealed", "re-labelled",
               "staged", "checked", "signed off", "set aside"],
    "adj": ["careful", "routine", "weekly", "prompt", "thorough", "scheduled", "standard",
            "joint", "documented", "supervised"],
    "problem": ["a torn pallet wrap", "a missing seal", "a blocked aisle", "a late truck",
                "a wet floor", "a mislabelled carton", "a dented crate", "an unreadable barcode"],
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
    "time": ["05:30", "06:00", "06:45", "07:15", "08:30", "09:00", "13:30", "14:00", "15:45",
             "17:30", "18:00", "21:00"],
    "zone": ["A", "B", "C", "D", "E", "F", "G", "H"],
    "small": ["two", "three", "four", "five", "six", "seven", "eight"],
    "partner": ["the harbour authority", "the city fire office", "the local truckers association",
                "the barangay council", "the regional customs office", "the municipal engineer"],
}

TEMPLATES = [
    "Trucks arriving at the {area} are checked in by the {role}, who {action} each {doc} before a bay is assigned.",
    "Every {goods} delivery is {action} on a {tool} and matched against the {doc}.",
    "When {problem} is found, the {role} records it on a {doc} and the load is {action} until it is cleared.",
    "On {weekday} the first {vehicle} is expected at {time}, and the {area} stays open until {time}.",
    "Zone {zone} holds {goods}; zone {zone} is kept for {goods} and is walked every {weekday}.",
    "The {role} walks the floor at {time} and again at {time} with a {tool} to confirm counts.",
    "Staff in the {area} follow a {adj} routine: unload, {action}, then move the pallets to zone {zone}.",
    "A {vehicle} that arrives without a {doc} waits at the {area} until the {role} can approve it.",
    "{goods} are stored in zone {zone} so that the {role} can reach them within {small} minutes.",
    "Each {adj} check ends with a signed {doc}, and {problem} is raised with {partner} when it repeats.",
    "The site works with {partner} on {adj} reviews of access, lighting and fire routes.",
    "Pickers collect {goods} in batches of {small} orders, and the {role} {action} each batch at the {area}.",
    "Outbound {vehicle} loads are planned the evening before, and the {doc} is printed by {time}.",
    "Damaged {goods} are {action}, photographed with a {tool}, and listed on a {doc} for the claim.",
    "During peak weeks a second {role} joins the {area} team, and the {adj} briefing moves to {time}.",
    "Returns of {goods} are taken to the {area}, where the {role} decides whether they go back to zone {zone}.",
    "Forklift lanes near the {area} are marked in yellow, and only a trained {role} may use the {tool} there.",
    "The {adj} handover between shifts takes place at {time} and covers open {doc} items and {problem}.",
    "Drivers of every {vehicle} must show a {doc} at the gate and wear a vest while in the {area}.",
    "{partner} was invited to a {adj} walk-through, which led to a new marking plan for zone {zone}.",
    "Cycle counts rotate through zones every week; zone {zone} is counted on {weekday} and zone {zone} on {weekday}.",
    "The {role} keeps a {adj} log of {problem}, and the pattern is reviewed with the team each {weekday}.",
    "Spare {tool} units are kept in a locked cabinet near the {area}, and the {role} signs them out.",
    "Rain delays are handled by moving {goods} under cover at the {area} before the next {vehicle} is received.",
    "Training for new {role} staff covers the {tool}, the {doc}, and what to do when {problem} appears.",
    "Housekeeping rounds are {adj}: aisles in zone {zone} are swept at {time} and the {area} at {time}.",
    "A {adj} audit of the {doc} files found that most records were complete, with {small} minor gaps closed the same week.",
]


class _Fill(dict):
    """Fills each {slot} in a template with a random word from VOCAB (a new pick per slot)."""

    def __init__(self, rng):
        super().__init__()
        self.rng = rng

    def __missing__(self, key):
        return self.rng.choice(VOCAB[key])


class Prose:
    def __init__(self, rng, forbid=()):
        self.rng = rng
        self.forbid = [f.lower() for f in forbid if f]

    def sentence(self):
        for _ in range(200):
            tpl = self.rng.choice(TEMPLATES)
            fill = _Fill(self.rng)
            # str.format_map asks for each repeated slot separately, so repeats get different words
            text = tpl.format_map(fill)
            text = text[0].upper() + text[1:]
            low = text.lower()
            if not any(f in low for f in self.forbid):
                return text
        raise RuntimeError("could not build a sentence free of the forbidden strings")

    def paragraph(self, n=None):
        n = n or self.rng.randint(4, 6)
        return " ".join(self.sentence() for _ in range(n))

    def paragraphs(self, k, n=None):
        return [self.paragraph(n) for _ in range(k)]
