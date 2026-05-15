"""
setup_db.py — Run this ONCE to create ult_database.db
Usage: python setup_db.py
"""

import sqlite3
import random
from datetime import date, timedelta

random.seed(42)
DB_PATH = "ult_database.db"

conn = sqlite3.connect(DB_PATH)
cur  = conn.cursor()

# ── TABLE 1: tobacco_batches ───────────────────────────────────────────────────
cur.execute("DROP TABLE IF EXISTS tobacco_batches")
cur.execute("""
CREATE TABLE tobacco_batches (
    batch_id        INTEGER PRIMARY KEY,
    variety         TEXT,
    region          TEXT,
    harvest_date    TEXT,
    moisture_pct    REAL,
    colour_score    INTEGER,
    lamina_score    INTEGER,
    weight_kg       REAL,
    aroma_score     INTEGER,
    primary_defect  TEXT,
    grade           TEXT
)
""")

VARIETIES = ["Burley", "Virginia FCV", "Dark Air-Cured", "Oriental"]
REGIONS   = ["Cagayan", "Ilocos Norte", "Ilocos Sur", "Abra", "Mountain Province"]
DEFECTS   = ["none","brown_spot","frog_eye","barn_burn","sand_damage","mould"]

def derive_grade(moisture, colour, lamina, defect):
    if defect in ["mould","barn_burn"] or moisture > 17 or colour < 3:
        return "REJECT"
    if moisture > 15 or lamina < 3:
        return "C"
    if colour >= 4 and lamina >= 4 and moisture <= 14:
        return "A1" if moisture <= 13 else "A2"
    return "B1" if colour >= 3 else "B2"

batch_rows = []
for i in range(1, 601):
    m = round(random.uniform(10.0, 20.0), 1)
    c = random.randint(1, 5)
    l = random.randint(1, 5)
    w = round(random.uniform(450, 550), 1)
    a = random.randint(1, 10)
    d = random.choices(DEFECTS, weights=[50,15,10,8,10,7])[0]
    v = random.choice(VARIETIES)
    r = random.choice(REGIONS)
    hd = date(2024,1,1) + timedelta(days=random.randint(0,180))
    g = derive_grade(m, c, l, d)
    batch_rows.append((i, v, r, str(hd), m, c, l, w, a, d, g))

cur.executemany("""
    INSERT INTO tobacco_batches VALUES (?,?,?,?,?,?,?,?,?,?,?)
""", batch_rows)
print(f"✅ tobacco_batches: {len(batch_rows)} rows")

# ── TABLE 2: soil_samples ──────────────────────────────────────────────────────
cur.execute("DROP TABLE IF EXISTS soil_samples")
cur.execute("""
CREATE TABLE soil_samples (
    sample_id           INTEGER PRIMARY KEY,
    field_id            TEXT,
    sample_date         TEXT,
    soil_type           TEXT,
    ph                  REAL,
    nitrogen_mg_kg      REAL,
    phosphorus_mg_kg    REAL,
    potassium_mg_kg     REAL,
    organic_matter_pct  REAL,
    moisture_pct        REAL,
    alert_flags         TEXT
)
""")

SOIL_TYPES = ["Sandy Loam","Clay Loam","Silty Clay","Loamy Sand"]
soil_rows  = []
for i in range(1, 301):
    ph = round(random.uniform(4.5, 8.0), 1)
    n  = round(random.uniform(10, 80), 1)
    p  = round(random.uniform(5, 60), 1)
    k  = round(random.uniform(50, 300), 1)
    om = round(random.uniform(0.5, 5.0), 1)
    ms = round(random.uniform(15, 55), 1)
    st = random.choice(SOIL_TYPES)
    fid = f"F{random.randint(1,50):03d}"
    sd  = date(2024,1,1) + timedelta(days=random.randint(0,180))
    alerts = []
    if ph < 5.5: alerts.append("low_pH")
    if ph > 7.5: alerts.append("high_pH")
    if n  < 25:  alerts.append("nitrogen_low")
    if p  < 15:  alerts.append("phosphorus_low")
    soil_rows.append((i, fid, str(sd), st, ph, n, p, k, om, ms,
                      "|".join(alerts) if alerts else "none"))

cur.executemany("""
    INSERT INTO soil_samples VALUES (?,?,?,?,?,?,?,?,?,?,?)
""", soil_rows)
print(f"✅ soil_samples: {len(soil_rows)} rows")

# ── TABLE 3: employees ─────────────────────────────────────────────────────────
cur.execute("DROP TABLE IF EXISTS employees")
cur.execute("""
CREATE TABLE employees (
    employee_id         TEXT PRIMARY KEY,
    department          TEXT,
    position            TEXT,
    start_date          TEXT,
    years_of_service    REAL,
    monthly_salary      REAL,
    vacation_leave_bal  INTEGER,
    sick_leave_bal      INTEGER,
    employment_status   TEXT,
    performance_rating  TEXT
)
""")

DEPTS = ["Quality Assurance","Field Operations","Processing Plant",
         "Logistics","Finance","HR","IT","Procurement"]
POSITIONS = ["Analyst","Supervisor","Manager","Technician",
             "Coordinator","Officer","Associate","Specialist"]
emp_rows = []
for i in range(250):
    eid   = f"EMP{1000+i}"
    dept  = random.choice(DEPTS)
    pos   = random.choice(POSITIONS)
    sd    = date(2015,1,1) + timedelta(days=random.randint(0,3000))
    yrs   = round((date(2024,6,1)-sd).days/365.25, 1)
    sal   = round(random.uniform(18000, 85000), 2)
    vl    = random.randint(0, 15)
    sl    = random.randint(0, 10)
    stat  = random.choices(["Active","On Leave","Probationary"],
                            weights=[80,10,10])[0]
    perf  = random.choice(["Outstanding","Very Satisfactory",
                            "Satisfactory","Unsatisfactory"])
    emp_rows.append((eid, dept, pos, str(sd), yrs, sal, vl, sl, stat, perf))

cur.executemany("""
    INSERT INTO employees VALUES (?,?,?,?,?,?,?,?,?,?)
""", emp_rows)
print(f"✅ employees: {len(emp_rows)} rows")

# ── TABLE 4: leave_applications ────────────────────────────────────────────────
cur.execute("DROP TABLE IF EXISTS leave_applications")
cur.execute("""
CREATE TABLE leave_applications (
    application_id  TEXT PRIMARY KEY,
    employee_id     TEXT,
    leave_type      TEXT,
    start_date      TEXT,
    end_date        TEXT,
    days_requested  INTEGER,
    reason          TEXT,
    status          TEXT,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
)
""")

LEAVE_TYPES = ["Sick Leave","Vacation Leave","Emergency Leave",
               "Maternity/Paternity Leave","Special Leave"]
REASONS = ["Medical consultation","Family emergency","Rest and recreation",
           "Child graduation","Personal matters","Hospital confinement",
           "Bereavement","Out-of-town travel"]
leave_rows = []
for i in range(400):
    aid  = f"LA{2024000+i}"
    eid  = f"EMP{random.randint(1000,1249)}"
    lt   = random.choice(LEAVE_TYPES)
    st   = date(2024,1,1) + timedelta(days=random.randint(0,180))
    days = random.randint(1,10)
    en   = st + timedelta(days=days-1)
    rsn  = random.choice(REASONS)
    stat = random.choices(["Approved","Pending","Rejected"],
                           weights=[65,25,10])[0]
    leave_rows.append((aid, eid, lt, str(st), str(en), days, rsn, stat))

cur.executemany("""
    INSERT INTO leave_applications VALUES (?,?,?,?,?,?,?,?)
""", leave_rows)
print(f"✅ leave_applications: {len(leave_rows)} rows")

conn.commit()
conn.close()
print(f"\n🎉 Database created: {DB_PATH}")
print("Tables: tobacco_batches, soil_samples, employees, leave_applications")