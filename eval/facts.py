"""Single source of truth for the fictional company's facts.

Everything in the generated corpus (and every computed gold answer in the
validator) comes from this module, so documents stay consistent with each other.
All people and organisations here are invented.
"""
import random

ORG = "Sampaguita Tidewater Logistics Inc."
SHORT = "STL"
FOUNDED = 2009
FOUNDER = "Dr. Rosario Villanueva-Tan"
HQ = "Iloilo City"

# Executives and department heads (also appear in roster and org chart).
CEO, CFO, COO, CTO, CHRO = ("Marcelo Dizon", "Teresita Abella", "Benjamin Ocampo",
                            "Liza Montenegro", "Carlo Fernandez")
HEAD_WH, HEAD_FLEET, HEAD_CUSTOMS, CONTROLLER = (
    "Nenita Ramos", "Jose Cuenca", "Amparo Salonga", "Dionisio Lazaro")
CEO_SINCE = 2018

# Financials, PHP millions.
REV_2025 = 842.6
NET_2025 = 61.4
SEGMENTS = [("Freight forwarding", 391.2), ("Warehousing", 214.8),
            ("Last-mile delivery", 168.3), ("Customs brokerage", 68.3)]
REV_2024 = 731.9
NET_2024 = 52.3
TRUCKS_2024 = 74
EMP_2024 = 52
assert round(sum(v for _, v in SEGMENTS), 1) == REV_2025

HUBS = ["Iloilo City", "Cebu City", "Davao City", "Subic"]
HUB_HEADCOUNT = {"Iloilo City": 28, "Cebu City": 14, "Davao City": 8, "Subic": 10}
N_EMP = sum(HUB_HEADCOUNT.values())  # 60

# Quarterly on-time delivery (%), shown ONLY in a chart image.
ONTIME = [("Q1", 91.4), ("Q2", 93.1), ("Q3", 95.8), ("Q4", 94.2)]
# Warehouse utilisation (%), shown ONLY in a PNG line chart.
UTIL_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
UTIL = {"Iloilo": [71, 74, 78, 81, 84, 88],
        "Cebu": [66, 69, 73, 79, 77, 82],
        "Subic": [58, 61, 60, 64, 69, 72]}
# Monthly shipments (thousands), native pptx chart.
SHIP = [("Jul", 12.4), ("Aug", 13.9), ("Sep", 15.2)]

# Budget 2026 (PHP millions): draft vs final (distractors).
BUDGET_DRAFT = {"Marketing": 3.2, "Equipment": 44.0, "IT": 8.5, "Training": 1.8}
BUDGET_FINAL = {"Marketing": 2.9, "Equipment": 41.0, "IT": 9.1, "Training": 1.8}
assert round(sum(BUDGET_DRAFT.values()), 1) == 57.5
assert round(sum(BUDGET_FINAL.values()), 1) == 54.8
CAPEX_REACH_STACKERS = 38.5

# Scanned contract.
CONTRACT = dict(no="STL-SC-2025-018", supplier="Banahaw Crate & Pallet Co.",
                value="4,850,000", months=36, start="1 March 2025", penalty="2.5",
                signer=CEO)

# Shipping label / receipt images.
LABEL = dict(tracking="STL-PH-0048213", to="Engr. Ramon Aquino", city="Davao City",
             weight="18.6", service="EXPRESS")
RECEIPT = dict(no="DR-0048213", amount="12,480.00", date="14 November 2025",
               by="J. Lacson")

CUSTOMS_FLOW = ["Receive documents", "Pre-clearance check", "Duty payment", "Bureau inspection",
                "Cargo release", "Delivery to consignee"]
APPROVAL_FLOW = ["Requester", "Department head", "CFO review", "Board vote"]

INCIDENTS = [("INC-2025-003", "Cebu City", "Pallet strap injury", 0),
             ("INC-2025-007", "Subic", "Forklift collision", 5),
             ("INC-2025-011", "Iloilo City", "Slip on wet dock", 2)]

TRAINING = [("Forklift Safety Refresher", "10 February 2026", "Iloilo City", 24),
            ("Customs Compliance Workshop", "17 March 2026", "Cebu City", 18),
            ("Leadership Retreat", "23 April 2026", "Baguio City", 12),
            ("Defensive Driving", "12 May 2026", "Subic", 30),
            ("Cold Chain Handling", "9 June 2026", "Davao City", 16)]

_FIRST = ["Maria", "Jose", "Angelica", "Ramon", "Katrina", "Eduardo", "Gloria", "Rafael",
          "Cristina", "Noel", "Imelda", "Arturo", "Josefina", "Emilio", "Lorna", "Gabriel",
          "Marites", "Dante", "Evelyn", "Victor", "Rosalinda", "Ferdinand", "Corazon",
          "Leandro", "Mylene", "Alfredo", "Bernadette", "Rogelio", "Shirley", "Nestor",
          "Fatima", "Armando", "Jocelyn", "Renato", "Divina", "Ernesto", "Luzviminda",
          "Hernando", "Pilar", "Wilfredo"]
_LAST = ["Santiago", "Mercado", "Dimaculangan", "Pascual", "Villareal", "Bautista",
         "Cabrera", "Delgado", "Escobar", "Fajardo", "Gatchalian", "Hizon", "Ilagan",
         "Jacinto", "Katigbak", "Lacson", "Magbanua", "Navarro", "Orteza", "Panganiban",
         "Quiambao", "Rosales", "Sarmiento", "Tolentino", "Uy", "Valdez", "Yap", "Zamora",
         "Aguilar", "Balagtas", "Castillo", "Dela Cruz", "Estrada", "Francisco", "Gonzales",
         "Herrera", "Isidro", "Javier", "Lim", "Morales"]
DEPTS = ["Operations", "Warehousing", "Fleet", "Finance", "HR", "IT", "Customs", "Sales"]
_SAL = {"Operations": (32000, 70000), "Warehousing": (24000, 52000), "Fleet": (22000, 58000),
        "Finance": (38000, 85000), "HR": (30000, 62000), "IT": (45000, 110000),
        "Customs": (35000, 78000), "Sales": (30000, 90000)}


def roster():
    """60 employees: 9 fixed leaders + 51 seeded random staff. Hub counts match HUB_HEADCOUNT.

    Row layout: [id, name, dept, hub, title, hire_year, monthly_salary_php]
    """
    rng = random.Random(2025)
    fixed = [("Executive", "Chief Executive Officer", CEO, 385000, 2009),
             ("Executive", "Chief Financial Officer", CFO, 310000, 2012),
             ("Executive", "Chief Operating Officer", COO, 305000, 2011),
             ("Executive", "Chief Technology Officer", CTO, 295000, 2016),
             ("Executive", "Chief Human Resources Officer", CHRO, 240000, 2014),
             ("Warehousing", "Head of Warehousing", HEAD_WH, 128000, 2013),
             ("Fleet", "Head of Fleet", HEAD_FLEET, 124000, 2012),
             ("Customs", "Head of Customs Brokerage", HEAD_CUSTOMS, 131000, 2015),
             ("Finance", "Controller", CONTROLLER, 118000, 2017)]
    hubs = [h for h, n in HUB_HEADCOUNT.items() for _ in range(n)]
    for _ in range(len(fixed)):  # the leaders all sit at the Iloilo HQ
        hubs.remove("Iloilo City")
    rng.shuffle(hubs)
    used = {f[2] for f in fixed}
    rows = []
    for dept, title, name, sal, yr in fixed:
        rows.append([name, dept, "Iloilo City", title, yr, sal])
    while len(rows) < N_EMP:
        name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        if name in used:
            continue
        used.add(name)
        dept = rng.choice(DEPTS)
        lo, hi = _SAL[dept]
        sal = rng.randrange(lo, hi, 500)
        rows.append([name, dept, hubs.pop(), f"{dept} Associate", rng.randint(2012, 2025), sal])
    # Make the top salary per department unique so "who earns most" has one answer.
    for dept in DEPTS:
        sals = sorted((r[5] for r in rows if r[1] == dept), reverse=True)
        if len(sals) > 1 and sals[0] == sals[1]:
            next(r for r in rows if r[1] == dept and r[5] == sals[0])[5] += 500
    return [[f"E{1000 + i}"] + r for i, r in enumerate(rows, 1)]


def sales():
    """Monthly sales by hub (PHP millions), summing exactly to REV_2025. Returns (months, {hub: [12]})."""
    rng = random.Random(77)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    base = {"Iloilo City": (270, 330), "Cebu City": (200, 260), "Davao City": (60, 100),
            "Subic": (120, 170)}
    t = {h: [] for h in HUBS}  # values in tenths of a million, to keep integer maths
    for i, _m in enumerate(months):
        for h in HUBS:
            if h == "Davao City" and i < 8:      # Davao hub opened mid-September 2025
                t[h].append(0)
                continue
            lo, hi = base[h]
            boost = 40 if i == 11 else 0         # December peak season
            t[h].append(rng.randint(lo, hi) + boost)
    diff = round(REV_2025 * 10) - sum(sum(v) for v in t.values())
    for i in range(12):                          # spread the correction over Iloilo
        t["Iloilo City"][i] += diff // 12
    t["Iloilo City"][11] += diff - (diff // 12) * 12
    return months, {h: [round(x / 10, 1) for x in v] for h, v in t.items()}


def suppliers():
    """48 suppliers. Row: [id, name, category, city, rating, annual_spend_php, status]"""
    rng = random.Random(31)
    cats = ["Packaging", "Pallets", "Fuel", "Maintenance", "IT Services", "Cleaning", "Security"]
    cities = ["Calamba", "Cebu City", "Iloilo City", "Davao City", "Olongapo", "Batangas City",
              "Bacolod", "Cagayan de Oro", "Cavite", "Laguna"]
    stems = ["Luntiang", "Banahaw", "Silangan", "Kanluran", "Mayon", "Taal", "Pinatubo",
             "Apo", "Samar", "Palawan", "Bukid", "Dagat", "Ilog", "Hangin", "Araw", "Bituin"]
    nouns = {"Packaging": "Packaging", "Pallets": "Crate & Pallet", "Fuel": "Petroleum",
             "Maintenance": "Fleet Services", "IT Services": "Systems", "Cleaning": "Janitorial",
             "Security": "Guard Services"}
    rows, used = [], set()
    while len(rows) < 47:
        cat = rng.choice(cats)
        name = f"{rng.choice(stems)} {nouns[cat]} Co."
        if name in used or name == CONTRACT["supplier"]:
            continue
        used.add(name)
        rows.append([name, cat, rng.choice(cities), round(rng.uniform(3.0, 4.9), 1),
                     rng.randrange(250000, 4500000, 5000),
                     rng.choice(["Active", "Active", "Active", "Under review"])])
    # The contract supplier from the scanned PDF (annual spend = one year of the 36-month contract).
    rows.append([CONTRACT["supplier"], "Pallets", "Calamba", 4.3, 1615000, "Active"])
    rows.sort(key=lambda r: r[0])
    spends = [r[4] for r in rows]
    assert len(set(spends)) == len(spends)
    return [[f"S{100 + i}"] + r for i, r in enumerate(rows, 1)]


def survey():
    """120 customer survey responses. Row: [id, city, score, segment, comment]"""
    rng = random.Random(9)
    cities = ["Iloilo City", "Cebu City", "Davao City", "Subic", "Bacolod"]
    comments = ["On time", "Driver was polite", "Package slightly damaged", "Great tracking",
                "Late by a day", "Fast customs clearing", "Billing was confusing"]
    return [[f"R{i:03d}", rng.choice(cities), rng.choice([3, 4, 4, 5, 5, 5, 2, 1]),
             rng.choice(["SME", "Enterprise"]), rng.choice(comments)] for i in range(1, 121)]


def trucks():
    rng = random.Random(5)
    kinds = ["Dry van"] * 41 + ["Reefer"] * 18 + ["Flatbed"] * 16 + ["Tanker"] * 12
    assert len(kinds) == 87
    rng.shuffle(kinds)
    return [{"id": f"TRK-{i:03d}", "type": k, "year": rng.randint(2014, 2025),
             "hub": rng.choice(HUBS)} for i, k in enumerate(kinds, 1)]


def gold():
    """Computed gold answers (strings) for questions that are not plain text lookups."""
    ros, (months, s), sup, sv = roster(), sales(), suppliers(), survey()
    tot = lambda h: round(sum(s[h]), 1)
    month_tot = [round(sum(s[h][i] for h in HUBS), 1) for i in range(12)]
    assert month_tot.count(max(month_tot)) == 1
    fleet = [r for r in ros if r[2] == "Fleet"]
    return {
        "growth": str(round(REV_2025 - REV_2024, 1)),
        "cebu_total": str(tot("Cebu City")),
        "davao_total": str(tot("Davao City")),
        "best_month": months[month_tot.index(max(month_tot))],
        "finance_count": str(sum(1 for r in ros if r[2] == "Finance")),
        "fleet_top": max(fleet, key=lambda r: r[6])[1],
        "pkg_count": str(sum(1 for r in sup if r[2] == "Packaging")),
        "rating45": str(sum(1 for r in sup if r[4] >= 4.5)),
        "top_spend": max(sup, key=lambda r: r[5])[1],
        "davao_happy": str(sum(1 for r in sv if r[1] == "Davao City" and r[2] >= 4)),
        "ceo_salary": str([r[6] for r in ros if r[1] == CEO][0]),
        "ceo_tenure": str(2025 - CEO_SINCE),
        "company_age": str(2026 - FOUNDED),
        "hires_needed": str(75 - N_EMP),
        "mkt_diff": str(round(BUDGET_DRAFT["Marketing"] - BUDGET_FINAL["Marketing"], 1)),
        "equip_diff": str(round(BUDGET_FINAL["Equipment"] - CAPEX_REACH_STACKERS, 1)),
        "ship_diff": str(round(SHIP[2][1] - SHIP[0][1], 1)),
        "lost_days": str(INCIDENTS[1][3]),
        "contract_rating": str([r[4] for r in sup if r[1] == CONTRACT["supplier"]][0]),
        # Chart / diagram / scanned / image answers come straight from the generator data.
        "ontime_q1": str(ONTIME[0][1]), "ontime_q3": str(ONTIME[2][1]),
        "ship_aug": str(SHIP[1][1]), "ship_sep": str(SHIP[2][1]),
        "util_iloilo_jun": str(UTIL["Iloilo"][5]), "util_cebu_apr": str(UTIL["Cebu"][3]),
        "util_subic_mar": str(UTIL["Subic"][2]),
        "util_top_may": max(UTIL, key=lambda k: UTIL[k][4]),
        "org_fleet_head": HEAD_FLEET, "org_customs_boss": COO,
        "flow_after_duty": CUSTOMS_FLOW[CUSTOMS_FLOW.index("Duty payment") + 1],
        "approval_after_dept": APPROVAL_FLOW[APPROVAL_FLOW.index("Department head") + 1],
        "scan_value": CONTRACT["value"].replace(",", ""), "scan_months": str(CONTRACT["months"]),
        "scan_penalty": CONTRACT["penalty"], "scan_signer": CONTRACT["signer"],
        "label_weight": LABEL["weight"], "label_service": LABEL["service"],
        "receipt_amount": RECEIPT["amount"].replace(",", ""), "receipt_by": RECEIPT["by"],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(gold(), indent=1))
