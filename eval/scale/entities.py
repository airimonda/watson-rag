"""Entities, fields and gold questions for the scale corpus.

Every one of the 480 files is about ONE invented site of the fictional "Sampaguita Tidewater
Logistics Inc." (an imaginary company).  All sites share the same six kinds of fields, with
different values, so search has to find the right *site*, not just the right field.

Everything here is deterministic.  `plan()` is the single source of truth: the generator builds
files from it, the question file is written from it, and check_scale.py recomputes it to verify
the facts that exist only inside images.
"""
import datetime
import os
import random

SEED = 20261126
TYPES = ["pdf", "pdf_scanned", "docx", "pptx", "xlsx", "csv", "md", "txt", "html", "json", "png", "jpg"]
EXT = {"pdf_scanned": "pdf"}            # every other type uses its own name as the extension
PER_TYPE = 40

FIELDS = ["budget", "headcount", "opened", "manager", "capacity", "ontime"]
NUMERIC = ["budget", "headcount", "capacity", "ontime"]      # fields that make sense as a quarterly series
# pdf and pptx test a chart, so they only draw numeric fields.  Every other type draws from all six.
FIELD_POOL = {t: FIELDS for t in TYPES}
FIELD_POOL["pdf"] = NUMERIC
FIELD_POOL["pptx"] = NUMERIC

LABEL = {"budget": "Annual budget", "headcount": "Headcount", "opened": "Opening date",
         "manager": "Site manager", "capacity": "Storage capacity", "ontime": "On-time delivery rate"}
QLABEL = {"budget": "Budget", "headcount": "Headcount", "capacity": "Storage capacity",
          "ontime": "On-time delivery rate"}       # chart wording of the numeric fields
UNIT = {"budget": "PHP million", "headcount": "staff", "opened": "date", "manager": "name",
        "capacity": "pallet positions", "ontime": "percent"}
METRIC = {"budget": "annual_budget_php_million", "headcount": "headcount_total", "opened": "opening_date",
          "manager": "site_manager", "capacity": "storage_capacity_pallets", "ontime": "on_time_delivery_pct"}
JSON_PATH = {"budget": "finance.budget.annual_php_million", "headcount": "workforce.headcount.total",
             "opened": "history.opening_date", "manager": "leadership.site_manager.name",
             "capacity": "facilities.storage.capacity_pallets", "ontime": "performance.delivery.on_time_pct"}
# Section title used for the gold fact in the md / txt files (placed mid-document).
SECTION = {"budget": "Budget and funding", "headcount": "Staffing levels", "opened": "History and opening",
           "manager": "Leadership", "capacity": "Storage capacity", "ontime": "Service performance"}
ORDINAL = ["first", "second", "third", "fourth"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]

NOUNS = ["Quay", "Depot", "Yard", "Hub", "Landing", "Terminal", "Wharf", "Station", "Crossing",
         "Point", "Works", "Annex", "Junction", "Row"]
CITIES = ["Iloilo City", "Cebu City", "Davao City", "Subic", "Baguio", "Batangas", "Cagayan de Oro",
          "Zamboanga", "Legazpi", "Tacloban", "Bacolod", "General Santos", "Naga", "Dumaguete",
          "Puerto Princesa", "Laoag", "Tuguegarao", "Olongapo", "Cabanatuan", "Lucena"]
FIRST = ["Maria", "Jose", "Angelica", "Ramon", "Katrina", "Eduardo", "Gloria", "Rafael", "Cristina",
         "Noel", "Imelda", "Arturo", "Josefina", "Emilio", "Lorna", "Gabriel", "Dolores", "Ernesto",
         "Felicidad", "Mario", "Nenita", "Teodoro", "Marites", "Alfredo", "Corazon", "Benigno",
         "Luzviminda", "Danilo", "Remedios", "Virgilio", "Aurora", "Hernando", "Liwayway", "Rodrigo",
         "Soledad", "Tomas", "Veronica", "Wilfredo", "Yolanda", "Zenaida"]
LAST = ["Abad", "Bautista", "Cabrera", "Dimaculangan", "Espiritu", "Fajardo", "Galang", "Hizon",
        "Ignacio", "Jimenez", "Kalaw", "Lacson", "Magsaysay", "Natividad", "Ongpin", "Pangilinan",
        "Quizon", "Roxas", "Salvador", "Tolentino", "Urbano", "Valdez", "Yap", "Zamora", "Arellano",
        "Borja", "Castillo", "Dela Cruz", "Escudero", "Fontanilla", "Gatchalian", "Hermosa",
        "Isidro", "Jacinto", "Lazaro", "Manalo", "Navarro", "Ocampo", "Padilla", "Reyes", "Santos",
        "Tañedo", "Uy", "Vergara", "Villanueva", "Aquino", "Bonifacio", "Concepcion", "Domingo",
        "Evangelista", "Ferrer", "Gonzales", "Honrado", "Imperial", "Javier", "Katigbak", "Luna"]

_ONSET = ["b", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr",
          "gr", "kl", "pr", "tr", "st", "sk", "fl"]
_VOWEL = ["a", "e", "i", "o", "u"]
_ENDING = ["a", "o", "ia", "en", "or", "in", "el", "ora", "ana", "uno", "ex", "ar"]


def _real_words():
    """Lower-case words of the system dictionary, so invented names are never real words."""
    path = "/usr/share/dict/words"
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        return {w.strip().lower() for w in f}


def _head_words(rng, n):
    """n invented, speakable, pairwise distinct first words (distinct even in their first 4 letters)."""
    real, words, prefixes = _real_words(), [], set()
    while len(words) < n:
        syl = rng.choice([1, 2, 2])
        w = "".join(rng.choice(_ONSET) + rng.choice(_VOWEL) for _ in range(syl)) + rng.choice(_ENDING)
        # no fi/fl/ff: PDF text extraction turns those into ligature characters, which would mangle names
        if len(w) < 5 or len(w) > 9 or w in real or w[:4] in prefixes or any(l in w for l in ("fi", "fl", "ff")):
            continue
        prefixes.add(w[:4])
        words.append(w.capitalize())
    return words


def one_decimal(v):
    """Round to one decimal and never end in .0 (so '72.0' cannot turn into '72' in a spreadsheet)."""
    v = round(v, 1)
    return round(v + 0.1, 1) if int(round(v * 10)) % 10 == 0 else v


def make_entities():
    """The 480 entities, in a fixed order (index = position in the list)."""
    rng = random.Random(SEED)
    n = len(TYPES) * PER_TYPE
    heads = _head_words(rng, n)
    out = []
    for i, head in enumerate(heads):
        opened = datetime.date(rng.randint(2008, 2024), rng.randint(1, 12), rng.randint(1, 28))
        out.append(dict(
            idx=i,
            name="%s %s" % (head, rng.choice(NOUNS)),
            city=rng.choice(CITIES),
            manager="%s %s" % (rng.choice(FIRST), rng.choice(LAST)),
            budget=one_decimal(rng.uniform(8.0, 95.0)),
            headcount=rng.randint(35, 880),
            opened=opened,
            capacity=rng.randrange(1200, 9800, 50),
            ontime=one_decimal(rng.uniform(86.0, 99.2)),
        ))
    return out


# ---------------------------------------------------------------- values and wording

def quarterly(e, field):
    """Four distinct quarterly values for a numeric field, around the site's yearly value."""
    rng = random.Random("%s-%s" % (e["idx"], field))
    base = e[field]
    while True:
        if field in ("budget", "ontime"):
            vals = [one_decimal(base * rng.uniform(0.9, 1.08)) for _ in range(4)]
            if field == "ontime":
                vals = [min(v, 99.8) for v in vals]
        else:
            vals = [int(round(base * rng.uniform(0.9, 1.08))) for _ in range(4)]
            if field == "capacity":
                vals = [int(round(v / 50.0)) * 50 for v in vals]
        if len(set(vals)) == 4:
            return vals


def fmt_number(field, v):
    """Plain display of one number: 41.2, 93.4, 5,400, 214."""
    if field in ("budget", "ontime"):
        return "%.1f" % v
    return "{:,}".format(v)


def date_text(d):
    return "%d %s %d" % (d.day, MONTHS[d.month - 1], d.year)


def fmt(e, field, v=None):
    """Sentence-ready value, e.g. 'PHP 41.2 million'.  v overrides the yearly number (chart quarters)."""
    v = e[field] if v is None else v
    if field == "budget":
        return "PHP %.1f million" % v
    if field == "headcount":
        return "%d staff" % v
    if field == "opened":
        return date_text(v)
    if field == "manager":
        return v
    if field == "capacity":
        return "{:,} pallet positions".format(v)
    return "%.1f percent" % v


def accept_of(e, field, v=None):
    """The strings a correct answer must contain (digits and short words, thousands commas ignored)."""
    v = e[field] if v is None else v
    if field in ("budget", "ontime"):
        return ["%.1f" % v]
    if field in ("headcount", "capacity"):
        return [str(v)]
    if field == "opened":
        return [str(v.day), MONTHS[v.month - 1], str(v.year)]
    return [v.split()[-1]]      # manager: the surname


def gold_tokens(e, field, v=None):
    """Strings that must appear exactly once in a file (at the gold place): the full date, the surname
    or the number.  Filler text and numbers are built so they never contain them."""
    if field == "opened":
        return [date_text(e["opened"])]
    return accept_of(e, field, v)[:1]


def fact_sentence(e, field):
    """One sentence stating a field (used in the narrative text of documents)."""
    n = e["name"]
    if field == "budget":
        return "The annual budget approved for %s is %s." % (n, fmt(e, field))
    if field == "headcount":
        return "%s employs %s across all shifts." % (n, fmt(e, field))
    if field == "opened":
        return "%s opened on %s." % (n, date_text(e["opened"]))
    if field == "manager":
        return "The site is managed by %s." % e["manager"]
    if field == "capacity":
        return "%s has a storage capacity of %s." % (n, fmt(e, field))
    return "%s delivers %s of its shipments on time." % (n, fmt(e, field))


# ---------------------------------------------------------------- question wording

TEMPLATES = {
    "budget": ["What is the annual budget for {n}?", "How much budget does {n} have this year?",
               "What budget was approved for {n}?"],
    "headcount": ["How many people work at {n}?", "What is the headcount at {n}?",
                  "How many staff does {n} have?"],
    "opened": ["When did {n} open?", "What is the opening date of {n}?",
               "On what date did {n} start operating?"],
    "manager": ["Who manages {n}?", "Who is the site manager at {n}?", "Who runs {n}?"],
    "capacity": ["What is the storage capacity of {n}?", "How many pallet positions does {n} have?",
                 "How much can {n} store?"],
    "ontime": ["What is the on-time delivery rate at {n}?",
               "What percentage of deliveries does {n} make on time?",
               "How reliable is {n} on delivery times?"],
}
QUARTER_TEMPLATES = {
    "budget": "What was the budget for {n} in the {q} quarter?",
    "headcount": "How many staff did {n} have in the {q} quarter?",
    "capacity": "What was the storage capacity at {n} in the {q} quarter?",
    "ontime": "What was the on-time delivery rate at {n} in the {q} quarter?",
}
# Types whose gold fact is a quarterly value read from a chart (pdf figure, pptx native chart, png chart).
CHART_TYPES = {"pdf", "pptx"}


def png_kind(field):
    """The png type draws a chart for numbers, an org diagram for the manager, a timeline for the date."""
    return {"manager": "org", "opened": "timeline"}.get(field, "chart")


def where_of(typ, e, field, q):
    m, lab = METRIC[field], LABEL[field]
    return {
        "pdf": "figure 1 (quarterly chart image), %s quarter" % ORDINAL[q] if q is not None else "",
        "pdf_scanned": "scanned page 2",
        "docx": "table 'Operating summary', row '%s'" % lab,
        "pptx": "native chart on the chart slide, %s quarter" % ORDINAL[q] if q is not None else "",
        "xlsx": "sheet 'Ledger', row with metric %s" % m,
        "csv": "row with metric %s" % m,
        "md": "section '%s'" % SECTION[field],
        "txt": "section '%s'" % SECTION[field].upper(),
        "html": "table 'Site data', row '%s'" % lab,
        "json": JSON_PATH[field],
        "png": {"chart": "chart image, %s quarter" % (ORDINAL[q] if q is not None else ""),
                "org": "org diagram", "timeline": "timeline diagram"}[png_kind(field)],
        "jpg": "printed text in the photo, line '%s'" % lab,
    }[typ]


def file_name(typ, i):
    return "%s_%03d.%s" % (typ, i + 1, EXT.get(typ, typ))


def plan():
    """List of 480 dicts: type, index, file, entity, field, quarter, and the gold question fields."""
    ents = make_entities()
    out = []
    for ti, typ in enumerate(TYPES):
        pool = FIELD_POOL[typ]
        for i in range(PER_TYPE):
            e = ents[ti * PER_TYPE + i]
            field = pool[i % len(pool)]
            rng = random.Random("q-%s-%d" % (typ, i))
            # a quarterly series is used by the chart types, and by png when its kind is a chart
            charted = typ in CHART_TYPES or (typ == "png" and png_kind(field) == "chart")
            q = rng.randrange(4) if charted else None
            if charted:
                v = quarterly(e, field)[q]
                question = QUARTER_TEMPLATES[field].format(n=e["name"], q=ORDINAL[q])
            else:
                v = None
                question = rng.choice(TEMPLATES[field]).format(n=e["name"])
            out.append(dict(
                type=typ, index=i, file=file_name(typ, i), entity=e, field=field, quarter=q,
                id="%s_%03d" % (typ, i + 1), question=question, answer=fmt(e, field, v),
                accept=accept_of(e, field, v), where=where_of(typ, e, field, q),
            ))
    return out


def question_record(p):
    """The questions.jsonl row (same schema as eval/questions.jsonl, plus entity and field)."""
    return {"id": p["id"], "question": p["question"], "answer": p["answer"], "accept": p["accept"],
            "sources": [{"file": p["file"], "where": p["where"]}], "type": p["type"],
            "entity": p["entity"]["name"], "field": p["field"]}
