"""
RoadSafe – NYC Traffic Collision Analytics Pipeline (CIS 444/544 Group 1)
Python script version of roadsafe_pipeline.ipynb / roadsafe_pipeline.html.

WHAT IT DOES
  Extract the 3 CSV files -> clean -> build a star schema in DuckDB -> answer the 10 business questions in SQL
  -> save result tables to results/ and charts to figures/.

HOW TO RUN (VS Code)
  1. Install the libraries once (in the VS Code terminal):
         pip install pandas numpy duckdb scipy matplotlib
     (if "pip" is not found, use:  python -m pip install pandas numpy duckdb scipy matplotlib)
  2. Keep crash_raw.csv, vehicle_raw.csv and person_raw.csv in a folder called data_raw next to this file
     (or anywhere in the project folder – the script searches for them).
  3. Run:  python roadsafe_pipeline.py     (takes about 1 minute)
  Output: results/ (CSV tables + roadsafe.duckdb) and figures/ (PNG charts) next to the data_raw folder.
"""

# # RoadSafe – NYC Traffic Collision Analytics (Deliverable 3)
# **CIS 444/544 – Group 1:** Busrat Jahan, Fahim Uzzaman, Cole Gibeau, Abishek Lwagun, Sanju Pokharel, Birad Rijal
# 
# End-to-end analytics pipeline: **Extract → Clean & Prepare → Transform (star schema + derived metrics) → Analyze (10 business questions in SQL) → Visualize & Interpret.**
# Engine: Python 3 + pandas for cleaning, **DuckDB (SQL)** for the dimensional model and every analytical query, matplotlib for charts.



import sys
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console: avoid errors on symbols like ≥
except Exception: pass
def _ensure_libraries():
    """Install any missing library into THIS Python (the one VS Code is using), then continue."""
    import importlib, subprocess
    need = {"pandas": "pandas", "numpy": "numpy", "duckdb": "duckdb", "scipy": "scipy", "matplotlib": "matplotlib"}
    missing = [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Installing missing libraries (one time only, about 1 minute):", ", ".join(missing))
        cmd = [sys.executable, "-m", "pip", "install", "--user", *missing]
        if subprocess.call(cmd) != 0:
            raise SystemExit("Automatic install failed. Copy this line into the terminal and press Enter:\n    "
                             + f'"{sys.executable}" -m pip install ' + " ".join(missing))
        importlib.invalidate_caches()
        import site
        if site.getusersitepackages() not in sys.path: sys.path.append(site.getusersitepackages())
import importlib.util
_ensure_libraries()
import pandas as pd, numpy as np, duckdb
import re, os, warnings
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import cKDTree
from scipy import stats
warnings.filterwarnings("ignore")
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_columns", 20)
import matplotlib; matplotlib.use("Agg")   # save charts to files instead of opening windows

def find_project_folder():
    """Return the folder that contains data_raw/crash_raw.csv (searching near this script and the current folder)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for root in [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()]:
        if os.path.isfile(os.path.join(root, "data_raw", "crash_raw.csv")): return root
        if os.path.isfile(os.path.join(root, "crash_raw.csv")):              # CSVs sitting next to the script
            os.makedirs(os.path.join(root, "data_raw"), exist_ok=True)
            for f in ("crash_raw.csv", "vehicle_raw.csv", "person_raw.csv"):
                src, dst = os.path.join(root, f), os.path.join(root, "data_raw", f)
                if os.path.isfile(src) and not os.path.isfile(dst):
                    import shutil; shutil.copy(src, dst)
            return root
    for root in [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()]:
        for dirpath, dirnames, filenames in os.walk(root):
            if "crash_raw.csv" in filenames and os.path.basename(dirpath) == "data_raw": return os.path.dirname(dirpath)
    raise SystemExit("Could not find data_raw/crash_raw.csv. Put the three CSV files in a folder named data_raw next to this script.")

PROJECT = find_project_folder()
os.chdir(PROJECT)
print("Project folder:", PROJECT)
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

# Chart style (validated categorical palette, recessive grid)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300","#6250d6","#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd","#cde2fb","#86b6ef","#3987e5","#1c5cab","#0d366b"])
plt.rcParams.update({"figure.dpi":110,"savefig.dpi":200,"font.size":10,"axes.titlesize":12,"axes.titleweight":"bold",
    "axes.edgecolor":"#bdbcb7","axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,"axes.grid":True,
    "grid.color":GRID,"grid.linewidth":0.7,"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
    "legend.frameon":False,"figure.facecolor":"white"})
BORO = {"Bronx":"BX","Brooklyn":"BK","Manhattan":"MN","Queens":"QN","Staten Island":"SI","Unknown":"?"}
def save(fig, name):
    fig.tight_layout(); fig.savefig(f"figures/{name}.png", bbox_inches="tight"); plt.close(fig); print("  saved figures/" + name + ".png")

con = duckdb.connect("results/roadsafe.duckdb")   # persistent analytical database
def q(sql):                                          # run SQL, return DataFrame
    df = con.sql(sql).df()
    for col in df.select_dtypes("float").columns:    # SUM() returns HUGEINT -> show whole numbers as integers
        if df[col].notna().all() and (df[col] % 1 == 0).all(): df[col] = df[col].astype("int64")
    return df


# ## Stage 1 – Data Extraction
# Load the three NYC Open Data extracts (calendar year 2025). The tables relate through `collision_id`
# (Crash 1 → many Vehicles, Crash 1 → many Persons), and Person also links to Vehicle through `vehicle_id`.



crash_raw   = pd.read_csv("data_raw/crash_raw.csv",   low_memory=False)
vehicle_raw = pd.read_csv("data_raw/vehicle_raw.csv", low_memory=False)
person_raw  = pd.read_csv("data_raw/person_raw.csv",  low_memory=False)
extract_summary = pd.DataFrame({
    "table":["crash_raw","vehicle_raw","person_raw"],
    "rows":[len(crash_raw),len(vehicle_raw),len(person_raw)],
    "columns":[crash_raw.shape[1],vehicle_raw.shape[1],person_raw.shape[1]],
    "min_date":[d.crash_date.min()[:10] for d in (crash_raw,vehicle_raw,person_raw)],
    "max_date":[d.crash_date.max()[:10] for d in (crash_raw,vehicle_raw,person_raw)]})
extract_summary.to_csv("results/stage1_extract_summary.csv", index=False)
print("\n" + str(extract_summary.to_string(max_rows=25) if hasattr(extract_summary, "to_string") else extract_summary))




# Referential integrity across the three sources (how the tables combine)
integrity = pd.DataFrame({
  "check":["Vehicle rows whose collision_id exists in Crash","Person rows whose collision_id exists in Crash",
           "Crashes with ≥1 vehicle record","Crashes with ≥1 person record","Person.vehicle_id matching Vehicle.vehicle_id (UUID)","Person.vehicle_id matching Vehicle.unique_id (hash)"],
  "result":[f"{vehicle_raw.collision_id.isin(crash_raw.collision_id).mean():.2%}",
            f"{person_raw.collision_id.isin(crash_raw.collision_id).mean():.2%}",
            f"{crash_raw.collision_id.isin(vehicle_raw.collision_id).mean():.2%}",
            f"{crash_raw.collision_id.isin(person_raw.collision_id).mean():.2%}",
            f"{person_raw.vehicle_id.isin(vehicle_raw.vehicle_id).mean():.2%}",
            f"{person_raw.vehicle_id.isin(vehicle_raw.unique_id).mean():.2%}"]})
# Finding: person.vehicle_id references vehicle.unique_id (not vehicle.vehicle_id) – used as the Person→Vehicle join key
print("\n" + str(integrity.to_string(max_rows=25) if hasattr(integrity, "to_string") else integrity))


# ## Stage 2 – Data Cleaning and Preparation
# Every rule below is logged to `results/stage2_cleaning_log.csv` with the number of records it affected.



log = []
def note(table, step, n, action): log.append({"table":table,"issue / step":step,"records_affected":int(n),"action":action})

# ---------- CRASH ----------
c = crash_raw.copy()
note("crash","Duplicate collision_id", c.collision_id.duplicated().sum(), "Checked – none found; no rows dropped")
c["crash_date"] = pd.to_datetime(c.crash_date.str[:10])
c["hour"] = c.crash_time.str.split(":").str[0].astype(int)
note("crash","crash_date stored as text with T00:00:00 suffix", len(c), "Parsed to DATE; hour extracted from crash_time")
note("crash","crash_time recorded as exactly 00:00", (c.crash_time=="00:00").sum(), "Kept, flagged (likely default/unknown time) – noted as limitation in hour analysis")

# Coordinates: (0,0) and points outside the NYC bounding box are invalid
bad_xy = (c.latitude.notna()) & ~c.latitude.between(40.45,40.95) | (c.longitude.notna()) & ~c.longitude.between(-74.30,-73.65)
note("crash","Latitude/longitude = 0 or outside NYC bounding box", bad_xy.sum(), "Set to NULL")
c.loc[bad_xy, ["latitude","longitude"]] = np.nan
note("crash","Latitude/longitude missing in source", crash_raw.latitude.isna().sum(), "Left NULL; excluded from map only")

# Text standardisation for streets
ABBR = [(r"\bAVENUE\b","AVE"),(r"\bSTREET\b","ST"),(r"\bBOULEVARD\b","BLVD"),(r"\bROAD\b","RD"),(r"\bPARKWAY\b","PKWY"),
        (r"\bEXPRESSWAY\b","EXPY"),(r"\bEXPWY\b","EXPY"),(r"\bDRIVE\b","DR"),(r"\bPLACE\b","PL"),(r"\bBRIDGE\b","BRG"),
        (r"\bEAST\b","E"),(r"\bWEST\b","W"),(r"\bNORTH\b","N"),(r"\bSOUTH\b","S"),(r"\bTURNPIKE\b","TPKE")]
def clean_street(s):
    if pd.isna(s): return np.nan
    s = re.sub(r"\s+"," ",str(s).upper().strip())
    for a,b in ABBR: s = re.sub(a,b,s)
    s = re.sub(r"\b(\d+)(ST|ND|RD|TH)\b", r"\1", s)        # 3RD AVE -> 3 AVE
    return s if s else np.nan
for col in ["on_street_name","cross_street_name","off_street_name"]:
    c[col] = c[col].map(clean_street)
note("crash","Street names in mixed case / spacing / suffix spellings", c.on_street_name.notna().sum(),
     "Upper-cased, whitespace collapsed, suffixes standardised (AVENUE→AVE, EXPRESSWAY/EXPWY→EXPY, 3RD→3)")

# Borough imputation: 1) ZIP→borough lookup, 2) nearest geocoded crash (KD-tree) for rows with coordinates
c["borough"] = c.borough.str.title().str.strip()
c["borough_source"] = np.where(c.borough.notna(),"reported",None)
miss0 = c.borough.isna().sum()
zip_map = c.dropna(subset=["borough","zip_code"]).groupby("zip_code").borough.agg(lambda s:s.mode()[0])
m = c.borough.isna() & c.zip_code.notna()
c.loc[m,"borough"] = c.loc[m,"zip_code"].map(zip_map); c.loc[m & c.borough.notna(),"borough_source"]="zip lookup"
known = c[c.borough_source=="reported"].dropna(subset=["latitude","longitude"])
tree = cKDTree(known[["latitude","longitude"]].values)
m = c.borough.isna() & c.latitude.notna()
_, idx = tree.query(c.loc[m,["latitude","longitude"]].values, k=1)
c.loc[m,"borough"] = known.borough.values[idx]; c.loc[m,"borough_source"]="nearest geocoded crash"
c["borough"] = c.borough.fillna("Unknown"); c.loc[c.borough=="Unknown","borough_source"]="unresolved"
note("crash","Borough missing (ZIP also missing on all of these rows)", miss0, f"Imputed {miss0-(c.borough=='Unknown').sum():,} via nearest geocoded crash; {(c.borough=='Unknown').sum():,} left 'Unknown'")

# Contributing factors: standardise labels; 'Unspecified' & 'Does Not Apply' = not reported
FIX = {"Illnes":"Illness","Cell Phone (hand-held)":"Cell Phone (hand-Held)","Reaction to Other Uninvolved Vehicle":"Reaction to Uninvolved Vehicle"}
NOT_REPORTED = {"Unspecified","Does Not Apply","1","80"}
fcols = [f"contributing_factor_vehicle_{i}" for i in range(1,6)]
for col in fcols: c[col] = c[col].str.strip().replace(FIX)
note("crash","Contributing factor 1 = 'Does Not Apply' / 'Unspecified' / blank",
     c.contributing_factor_vehicle_1.isin(NOT_REPORTED).sum()+c.contributing_factor_vehicle_1.isna().sum(),
     "Kept; mapped to factor group 'Not Reported' and excluded from factor-share denominators")

# Injury counts: verify non-negative integers and consistency of component counts
neg = (c.filter(like="number_of").lt(0)).any(axis=1).sum()
note("crash","Negative injury / fatality counts", neg, "None found")
comp = c.number_of_pedestrians_injured+c.number_of_cyclist_injured+c.number_of_motorist_injured
note("crash","persons_injured ≠ pedestrians+cyclists+motorists injured", (comp!=c.number_of_persons_injured).sum(),
     "Kept persons_injured as total; component gap reported as 'other/unclassified'")

# ---------- VEHICLE ----------
v = vehicle_raw.copy()
note("vehicle","Duplicate vehicle_id / unique_id", v.vehicle_id.duplicated().sum(), "Checked – none found")
bad_year = v.vehicle_year.notna() & ~v.vehicle_year.between(1950, 2026)
note("vehicle","vehicle_year outside 1950–2026 (e.g., 9999)", bad_year.sum(), "Set to NULL")
v.loc[bad_year,"vehicle_year"] = np.nan
bad_occ = v.vehicle_occupants > 60
note("vehicle","vehicle_occupants > 60 (e.g., 678)", bad_occ.sum(), "Set to NULL")
v.loc[bad_occ,"vehicle_occupants"] = np.nan

def vgroup(t):
    if pd.isna(t): return "Unknown"
    t = str(t).upper().strip()
    if re.search(r"UNK|^UNKNOWN$|^OTHER$", t): return "Unknown"
    if re.search(r"E-?BIKE|ELECTRIC BIKE|E BIKE|EBIKE|PEDAL ASSIST", t): return "E-Bike"
    if re.search(r"SCOOT|E-SC|STAND", t) and "MOTOR" not in t: return "E-Scooter / Scooter"
    if re.search(r"^BIKE$|BICYCLE|PEDICAB|CITI", t): return "Bicycle"
    if re.search(r"MOTORCYCLE|MOTORBIKE|MOPED|MINIBIKE|DIRT BIKE|MOTORSCOOTER|VESPA", t): return "Motorcycle / Moped"
    if re.search(r"AMBUL|AMBU|^AMB|EMS|FIRE|FDNY|POLICE|NYPD", t): return "Emergency Vehicle"
    if re.search(r"BUS", t): return "Bus"
    if re.search(r"TAXI|LIMO|LIVERY|CAB$", t) and "CHASSIS" not in t: return "Taxi / Livery"
    if re.search(r"STATION WAGON|SPORT UTILITY|SUV|SUBN", t): return "SUV / Station Wagon"
    if re.search(r"SEDAN|CONVERTIBLE|3-DOOR|2 DR|4 DR|COUPE|HATCH", t): return "Sedan"
    if re.search(r"PICK|^PK$|^VAN$|VAN CAMP|MINIVAN", t): return "Pick-up / Van"
    if re.search(r"TRUCK|TRACTOR|DUMP|FLAT|GARBAGE|REFUSE|TANKER|TOW|CHASSIS|CARRY ALL|MIXER|BOX|TRAIL|SANITATION|"
                 r"BEVERAGE|REFRIG|ARMORED|STAKE|LIFT|FORK|BULK|OPEN BODY|COMMERCIAL|DELIV|USPS|UPS|POSTAL|SNOW|MULTI-WHEEL|PALLET", t):
        return "Truck / Commercial"
    return "Other"
v["vehicle_type_raw"] = v.vehicle_type
v["vehicle_group"] = v.vehicle_type.map(vgroup)
note("vehicle", f"vehicle_type has {vehicle_raw.vehicle_type.nunique()} raw spellings (e.g., AMBULANCE/ambulance/AMBU)",
     v.vehicle_type.notna().sum(), "Mapped to 13 standard vehicle groups by rule-based regex")
note("vehicle","vehicle_type missing", vehicle_raw.vehicle_type.isna().sum(), "Assigned group 'Unknown'")
for col in ["contributing_factor_1","contributing_factor_2"]: v[col] = v[col].str.strip().replace(FIX)

# ---------- PERSON ----------
p = person_raw.copy()
note("person","Duplicate person record (unique_id)", p.unique_id.duplicated().sum(), "Checked – none found")
bad_age = p.person_age.notna() & ~p.person_age.between(0,110)
note("person","person_age < 0 or > 110 (e.g., -7973, 11,082,020)", bad_age.sum(), "Set to NULL")
p.loc[bad_age,"person_age"] = np.nan
note("person","person_age missing", person_raw.person_age.isna().sum(), "Left NULL; age group 'Unknown'")
p["age_group"] = pd.cut(p.person_age,[-1,17,24,34,44,54,64,74,200],
                        labels=["0-17","18-24","25-34","35-44","45-54","55-64","65-74","75+"]).cat.add_categories("Unknown").fillna("Unknown").astype(str)
note("person","person_injury = 'Unspecified'", (p.person_injury=="Unspecified").sum(),
     "Interpreted as 'no injury reported' (NYPD convention); kept as its own status, not dropped")

cleaning_log = pd.DataFrame(log); cleaning_log.to_csv("results/stage2_cleaning_log.csv", index=False)
print("\n" + str(cleaning_log.to_string(max_rows=25) if hasattr(cleaning_log, "to_string") else cleaning_log))




c.borough_source.value_counts().rename("crashes").to_frame()


# ## Stage 3 – Transformation: build the star/snowflake schema (D2 ERD) in DuckDB
# Dimensions and facts follow the D2 ERD exactly; surrogate keys are generated with `ROW_NUMBER()`.
# Derived fields added: `injury_crash` flag, `severity_index` = 1×injured + 5×killed, `time_period`, `weekday`, `age_group`, `vehicle_group`, `factor_group`.



con.register("c_stage", c); con.register("v_stage", v); con.register("p_stage", p)
con.sql("""
CREATE OR REPLACE TABLE dim_borough AS
SELECT ROW_NUMBER() OVER (ORDER BY borough) AS borough_key, borough AS borough_name
FROM (SELECT DISTINCT borough FROM c_stage);

CREATE OR REPLACE TABLE dim_date AS
SELECT CAST(strftime(d,'%Y%m%d') AS INT) AS date_key, d AS full_date, year(d) AS year, month(d) AS month,
       strftime(d,'%b') AS month_name, dayname(d) AS weekday, isodow(d) AS weekday_num,
       CASE WHEN isodow(d) IN (6,7) THEN 'Weekend' ELSE 'Weekday' END AS day_type,
       CASE WHEN month(d) IN (12,1,2) THEN 'Winter' WHEN month(d) IN (3,4,5) THEN 'Spring'
            WHEN month(d) IN (6,7,8) THEN 'Summer' ELSE 'Fall' END AS season
FROM (SELECT CAST(range AS DATE) AS d FROM range(DATE '2025-01-01', DATE '2026-01-01', INTERVAL 1 DAY));

CREATE OR REPLACE TABLE dim_time AS
SELECT h AS time_key, h AS hour,
       CASE WHEN h BETWEEN 0 AND 5 THEN 'Late Night (0-5)' WHEN h BETWEEN 6 AND 9 THEN 'Morning Rush (6-9)'
            WHEN h BETWEEN 10 AND 14 THEN 'Midday (10-14)' WHEN h BETWEEN 15 AND 18 THEN 'Evening Rush (15-18)'
            ELSE 'Night (19-23)' END AS time_period
FROM range(0,24) t(h);

-- Location grain: intersection (on & cross street) or street segment, within a borough
CREATE OR REPLACE TABLE loc_stage AS
SELECT *, CASE WHEN on_street_name IS NOT NULL AND cross_street_name IS NOT NULL
                 THEN least(on_street_name,cross_street_name) || ' & ' || greatest(on_street_name,cross_street_name)
               WHEN on_street_name IS NOT NULL THEN on_street_name
               WHEN off_street_name IS NOT NULL THEN off_street_name
               ELSE 'UNKNOWN LOCATION' END AS street,
          CASE WHEN on_street_name IS NOT NULL AND cross_street_name IS NOT NULL THEN 'Intersection'
               WHEN on_street_name IS NOT NULL THEN 'Street segment'
               WHEN off_street_name IS NOT NULL THEN 'Address' ELSE 'Unknown' END AS location_type
FROM c_stage;

CREATE OR REPLACE TABLE dim_location AS
SELECT ROW_NUMBER() OVER (ORDER BY b.borough_key, l.street) AS location_key, b.borough_key, l.street, l.location_type,
       median(l.latitude) AS latitude, median(l.longitude) AS longitude
FROM loc_stage l JOIN dim_borough b ON b.borough_name = l.borough
GROUP BY b.borough_key, l.street, l.location_type;

CREATE OR REPLACE TABLE fact_crash AS
SELECT l.collision_id, CAST(strftime(l.crash_date,'%Y%m%d') AS INT) AS date_key, l.hour AS time_key, dl.location_key,
       1 AS crash_count,
       l.number_of_persons_injured AS persons_injured, l.number_of_persons_killed AS persons_killed,
       l.number_of_pedestrians_injured AS pedestrians_injured, l.number_of_pedestrians_killed AS pedestrians_killed,
       l.number_of_cyclist_injured AS cyclists_injured, l.number_of_cyclist_killed AS cyclists_killed,
       l.number_of_motorist_injured AS motorists_injured, l.number_of_motorist_killed AS motorists_killed,
       CASE WHEN l.number_of_persons_injured + l.number_of_persons_killed > 0 THEN 1 ELSE 0 END AS injury_crash,
       l.number_of_persons_injured + 5*l.number_of_persons_killed AS severity_index,
       l.latitude, l.longitude, l.borough_source
FROM loc_stage l
JOIN dim_borough b ON b.borough_name = l.borough
JOIN dim_location dl ON dl.borough_key = b.borough_key AND dl.street = l.street AND dl.location_type = l.location_type;
""")

# Contributing factor dimension + bridge (unpivot the 5 crash-level factor columns)
fac_long = c.melt(id_vars="collision_id", value_vars=fcols, var_name="pos", value_name="factor_name").dropna()
fac_long["factor_position"] = fac_long.pos.str[-1].astype(int)
con.register("fac_long", fac_long)
con.sql(f"""
CREATE OR REPLACE TABLE dim_contributing_factor AS
SELECT ROW_NUMBER() OVER (ORDER BY factor_name) AS factor_key, factor_name,
       CASE WHEN factor_name IN ({",".join("'"+x+"'" for x in NOT_REPORTED)}) THEN 'Not Reported'
            WHEN regexp_matches(factor_name,'Inattention|Distraction|Cell Phone|Texting|Electronic|Outside Car|Passenger Distraction|Eating') THEN 'Distraction'
            WHEN regexp_matches(factor_name,'Pavement|Glare|View Obstructed|Obstruction|Lane Marking|Traffic Control Device|Shoulders|Animals') THEN 'Environment / Road'
            WHEN regexp_matches(factor_name,'Yield|Traffic Control|Turning Improperly|Backing|Lane|Passing|Following Too Closely|Unsafe Speed|Aggressive|Inexperience') THEN 'Driver Error / Behavior'
            WHEN regexp_matches(factor_name,'Alcohol|Drugs|Prescription|Fell Asleep|Fatigued|Illness|Lost Consciousness|Physical Disability') THEN 'Impairment / Condition'
            WHEN regexp_matches(factor_name,'Pedestrian|Bicyclist') THEN 'Pedestrian / Cyclist Error'
            WHEN regexp_matches(factor_name,'Brakes|Steering|Tire|Accelerator|Headlights|Tow Hitch|Windshield|Vehicle Vandalism|Other Lighting') THEN 'Vehicle Defect'
            ELSE 'Other' END AS factor_group
FROM (SELECT DISTINCT factor_name FROM fac_long
      UNION SELECT DISTINCT contributing_factor_1 FROM v_stage WHERE contributing_factor_1 IS NOT NULL);

CREATE OR REPLACE TABLE bridge_crash_factor AS
SELECT f.collision_id, f.factor_position, d.factor_key
FROM fac_long f JOIN dim_contributing_factor d USING (factor_name);

CREATE OR REPLACE TABLE dim_vehicle_type AS
SELECT ROW_NUMBER() OVER (ORDER BY vehicle_group) AS vehicle_type_key, vehicle_group AS vehicle_type_name
FROM (SELECT DISTINCT vehicle_group FROM v_stage);

CREATE OR REPLACE TABLE fact_vehicle AS
SELECT v.unique_id AS vehicle_id, v.vehicle_id AS vehicle_uuid, v.collision_id, t.vehicle_type_key, CAST(v.vehicle_year AS INT) AS vehicle_year,
       CAST(v.vehicle_occupants AS INT) AS vehicle_occupants, v.vehicle_type_raw, v.driver_sex, v.pre_crash,
       fk.factor_key AS factor_key_1
FROM v_stage v JOIN dim_vehicle_type t ON t.vehicle_type_name = v.vehicle_group
LEFT JOIN dim_contributing_factor fk ON fk.factor_name = v.contributing_factor_1;

CREATE OR REPLACE TABLE dim_person_type AS
SELECT ROW_NUMBER() OVER (ORDER BY person_type) AS person_type_key, person_type AS person_type_name
FROM (SELECT DISTINCT person_type FROM p_stage);

CREATE OR REPLACE TABLE dim_injury_status AS
SELECT ROW_NUMBER() OVER (ORDER BY person_injury) AS injury_status_key, person_injury AS injury_status
FROM (SELECT DISTINCT person_injury FROM p_stage);

CREATE OR REPLACE TABLE fact_person AS
SELECT p.person_id, p.collision_id, p.vehicle_id, pt.person_type_key, i.injury_status_key,
       CAST(p.person_age AS INT) AS person_age, p.age_group, p.person_sex, p.safety_equipment, p.ejection
FROM p_stage p JOIN dim_person_type pt ON pt.person_type_name = p.person_type
JOIN dim_injury_status i ON i.injury_status = p.person_injury;
""")
con.sql("""CREATE OR REPLACE TABLE stg_crash_clean AS
           SELECT collision_id, on_street_name, cross_street_name, off_street_name, borough, borough_source FROM c_stage""")
schema = q("""SELECT table_name, estimated_size AS rows, column_count AS columns FROM duckdb_tables()
              WHERE table_name NOT LIKE '%stage%' AND table_name NOT LIKE 'stg%' ORDER BY table_name""")
schema.to_csv("results/stage3_schema_tables.csv", index=False)
print("\n" + str(schema.to_string(max_rows=25) if hasattr(schema, "to_string") else schema))


# ### Validation of the transformed model
# Each check compares the star schema against the raw source – all must pass before analysis.



val = q("""
SELECT 'Crash rows preserved' AS check_name, (SELECT COUNT(*) FROM fact_crash) AS model_value, 85559 AS source_value UNION ALL
SELECT 'Vehicle rows preserved', (SELECT COUNT(*) FROM fact_vehicle), 170045 UNION ALL
SELECT 'Person rows preserved', (SELECT COUNT(*) FROM fact_person), 292125 UNION ALL
SELECT 'Persons injured: crash table', (SELECT SUM(persons_injured) FROM fact_crash), (SELECT SUM(number_of_persons_injured) FROM c_stage) UNION ALL
SELECT 'Persons injured: person table vs crash table', (SELECT COUNT(*) FROM fact_person JOIN dim_injury_status USING(injury_status_key) WHERE injury_status='Injured'), (SELECT SUM(persons_injured) FROM fact_crash) UNION ALL
SELECT 'Persons killed: person table vs crash table', (SELECT COUNT(*) FROM fact_person JOIN dim_injury_status USING(injury_status_key) WHERE injury_status='Killed'), (SELECT SUM(persons_killed) FROM fact_crash) UNION ALL
SELECT 'Orphan fact_crash keys (date/time/location)', (SELECT COUNT(*) FROM fact_crash f LEFT JOIN dim_date d USING(date_key) LEFT JOIN dim_time t USING(time_key) LEFT JOIN dim_location l USING(location_key) WHERE d.date_key IS NULL OR t.time_key IS NULL OR l.location_key IS NULL), 0
""")
val["status"] = np.where(val.model_value==val.source_value,"PASS","FAIL")
val.to_csv("results/stage3_validation.csv", index=False)
print("\n" + str(val.to_string(max_rows=25) if hasattr(val, "to_string") else val))


# ## Stage 4 & 5 – Analysis, Visualization and Interpretation of the 10 Business Questions (D2)
# Core calculated metrics used throughout:
# * **Injury Crash Rate (%)** = crashes with (injured + killed) > 0 ÷ total crashes × 100
# * **Severity Index (SI)** = 1 × persons injured + 5 × persons killed (per crash, then summed/averaged)
# * **MoM Growth (%)** = (metric_t − metric_t−1) ÷ metric_t−1 × 100
# * **Location Persistence Score** = number of distinct months (0–12) with ≥ 1 injury crash at a location



SQL = {}   # every analytical query is stored here and exported to queries.sql


# ### Q1. How do traffic accidents and injuries change across the months of 2025?



SQL["Q1"] = """
WITH m AS (
  SELECT d.month, d.month_name, COUNT(DISTINCT d.full_date) AS days,
         COUNT(*) AS crashes, SUM(f.injury_crash) AS injury_crashes,
         SUM(f.persons_injured) AS persons_injured, SUM(f.persons_killed) AS persons_killed,
         SUM(f.severity_index) AS severity_index
  FROM fact_crash f JOIN dim_date d USING (date_key)
  GROUP BY d.month, d.month_name)
SELECT month, month_name, crashes,
       ROUND(crashes / days, 1)                              AS crashes_per_day,
       injury_crashes, persons_injured, persons_killed,
       ROUND(100.0 * injury_crashes / crashes, 1)            AS injury_crash_rate_pct,
       ROUND(severity_index / crashes, 3)                    AS si_per_crash,
       ROUND(100.0 * (crashes - LAG(crashes) OVER w) / LAG(crashes) OVER w, 1)                 AS crashes_mom_pct,
       ROUND(100.0 * (persons_injured - LAG(persons_injured) OVER w) / LAG(persons_injured) OVER w, 1) AS injured_mom_pct
FROM m WINDOW w AS (ORDER BY month)
ORDER BY month"""
q1 = q(SQL["Q1"]); q1.to_csv("results/Q1_monthly.csv", index=False)
print("\n" + str(q1.to_string(max_rows=25) if hasattr(q1, "to_string") else q1))




fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios":[1.4,1]})
ax[0].bar(q1.month_name, q1.crashes_per_day, color=BLUE, width=0.62, label="Crashes per day")
ax[0].plot(q1.month_name, q1.persons_injured/q1.crashes*q1.crashes_per_day, color=ORANGE, marker="o", lw=2, label="Persons injured per day")
for x, y in zip(q1.month_name, q1.crashes_per_day): ax[0].text(x, y+3, f"{y:.0f}", ha="center", fontsize=8, color=INK2)
ax[0].set_ylabel("Per day (normalised for month length)"); ax[0].set_ylim(0, 300); ax[0].legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
ax[0].set_title("Q1. Monthly crash volume and injuries, NYC 2025")
ax[1].plot(q1.month_name, q1.injury_crash_rate_pct, color=AQUA, marker="o", lw=2)
for x, y in zip(q1.month_name, q1.injury_crash_rate_pct): ax[1].text(x, y+0.4, f"{y:.1f}%", ha="center", fontsize=8, color=INK2)
ax[1].set_ylabel("Injury crash rate (%)"); ax[1].set_ylim(q1.injury_crash_rate_pct.min()-3, q1.injury_crash_rate_pct.max()+3)
ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax[1].set_xlabel("Month (2025)")
save(fig, "Q1_monthly_trend")




# Season comparison + correlation between volume and severity
season = q("""SELECT d.season, COUNT(*) crashes, ROUND(COUNT(*)/COUNT(DISTINCT d.full_date),1) crashes_per_day,
              ROUND(100*AVG(injury_crash),1) injury_crash_rate_pct, ROUND(AVG(severity_index),3) si_per_crash
              FROM fact_crash f JOIN dim_date d USING(date_key) GROUP BY 1 ORDER BY crashes_per_day DESC""")
r, pval = stats.pearsonr(q1.crashes_per_day, q1.injury_crash_rate_pct)
print(f"Pearson r (crashes/day vs injury-crash rate, 12 months) = {r:.2f}, p = {pval:.3f}")
print("\n" + str(season.to_string(max_rows=25) if hasattr(season, "to_string") else season))


# ### Q2. Which boroughs have the most accidents, and how do injury-related accidents compare?



SQL["Q2"] = """
SELECT b.borough_name AS borough,
       COUNT(*)                                           AS crashes,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_of_crashes_pct,
       SUM(f.injury_crash)                                AS injury_crashes,
       ROUND(100.0 * AVG(f.injury_crash), 1)              AS injury_crash_rate_pct,
       SUM(f.persons_injured)                             AS persons_injured,
       SUM(f.persons_killed)                              AS persons_killed,
       ROUND(1000.0 * SUM(f.persons_killed) / COUNT(*), 2) AS deaths_per_1000_crashes,
       ROUND(AVG(f.severity_index), 3)                    AS si_per_crash,
       RANK() OVER (ORDER BY COUNT(*) DESC)               AS rank_by_volume,
       RANK() OVER (ORDER BY AVG(f.injury_crash) DESC)    AS rank_by_injury_rate
FROM fact_crash f
JOIN dim_location l USING (location_key)
JOIN dim_borough  b USING (borough_key)
WHERE b.borough_name <> 'Unknown'
GROUP BY b.borough_name
ORDER BY crashes DESC"""
q2 = q(SQL["Q2"]); q2.to_csv("results/Q2_borough.csv", index=False)
print("\n" + str(q2.to_string(max_rows=25) if hasattr(q2, "to_string") else q2))




fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
o = q2.sort_values("crashes")
ax[0].barh(o.borough, o.crashes, color=BLUE, height=0.6); ax[0].set_title("Total crashes", fontsize=11)
ax[1].barh(o.borough, o.injury_crash_rate_pct, color=ORANGE, height=0.6); ax[1].set_title("Injury crash rate (%)", fontsize=11)
ax[2].barh(o.borough, o.deaths_per_1000_crashes, color=RED, height=0.6); ax[2].set_title("Deaths per 1,000 crashes", fontsize=11)
for a, col, fmt in [(ax[0],"crashes","{:,.0f}"),(ax[1],"injury_crash_rate_pct","{:.1f}%"),(ax[2],"deaths_per_1000_crashes","{:.2f}")]:
    for y, val_ in zip(o.borough, o[col]): a.text(val_, y, " "+fmt.format(val_), va="center", fontsize=8, color=INK2)
    a.grid(axis="y", visible=False); a.set_xlim(0, o[col].max()*1.25)
ax[0].xaxis.set_major_formatter(mtick.FuncFormatter(lambda x_, _: f"{x_:,.0f}"))
fig.suptitle("Q2. Crash volume vs. crash severity by borough, NYC 2025", fontweight="bold", x=0.01, ha="left")
save(fig, "Q2_borough_comparison")




# Is the injury-crash rate independent of borough?  Chi-square test of independence
ct = q2.set_index("borough")[["injury_crashes"]].assign(non_injury=q2.set_index("borough").crashes - q2.set_index("borough").injury_crashes)
chi2, p_b, dof, _ = stats.chi2_contingency(ct.values)
print(f"Chi-square (borough × injury crash): χ²={chi2:.1f}, dof={dof}, p={p_b:.2e}")


# ### Q3. During which hours and days of the week do most accidents happen?



SQL["Q3"] = """
SELECT d.weekday_num, d.weekday, t.hour, t.time_period,
       COUNT(*) AS crashes, SUM(f.injury_crash) AS injury_crashes,
       ROUND(100.0 * AVG(f.injury_crash), 1) AS injury_crash_rate_pct
FROM fact_crash f
JOIN dim_date d USING (date_key)
JOIN dim_time t USING (time_key)
GROUP BY ALL
ORDER BY d.weekday_num, t.hour"""
q3 = q(SQL["Q3"]); q3.to_csv("results/Q3_hour_weekday.csv", index=False)
q3_period = q("""SELECT t.time_period, d.day_type, COUNT(*) crashes,
                 ROUND(100*AVG(f.injury_crash),1) injury_crash_rate_pct, ROUND(AVG(f.severity_index),3) si_per_crash,
                 SUM(f.persons_killed) killed
                 FROM fact_crash f JOIN dim_time t USING(time_key) JOIN dim_date d USING(date_key)
                 GROUP BY ALL ORDER BY min(t.hour), d.day_type""")
q3_period.to_csv("results/Q3_time_period.csv", index=False)
q3.pivot_table(index="weekday", columns="hour", values="crashes").reindex(
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).iloc[:, ::3]




hm = q3.pivot_table(index="weekday", columns="hour", values="crashes").reindex(
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
fig, ax = plt.subplots(figsize=(12, 3.9))
im = ax.imshow(hm.values, cmap=SEQ, aspect="auto")
ax.set_xticks(range(24)); ax.set_xticklabels(range(24)); ax.set_yticks(range(7)); ax.set_yticklabels(hm.index)
ax.set_xlabel("Hour of day"); ax.grid(False)
for i in range(7):
    for j in range(24):
        val_ = hm.values[i, j]; ax.text(j, i, f"{val_:.0f}", ha="center", va="center", fontsize=6.5,
                                        color="white" if val_ > hm.values.max()*0.6 else INK)
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("Crashes")
ax.set_title("Q3. Crash count by weekday and hour, NYC 2025")
save(fig, "Q3_hour_weekday_heatmap")




hr = q3.groupby("hour").agg(crashes=("crashes","sum"), inj=("injury_crashes","sum")).reset_index()
hr["rate"] = 100*hr.inj/hr.crashes
wk = q3.assign(dt=np.where(q3.weekday_num>=6,"Weekend","Weekday")).groupby(["dt","hour"]).agg(c=("crashes","sum"),i=("injury_crashes","sum")).reset_index()
wk["rate"] = 100*wk.i/wk.c
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(hr.hour, hr.crashes, color=BLUE, width=0.7); ax[0].set_title("Crashes by hour (all days)", fontsize=11)
ax[0].set_xlabel("Hour of day"); ax[0].set_ylabel("Crashes")
ax[0].annotate("00:00 includes ~1,740\nrecords logged at exactly midnight", xy=(0, hr.crashes[0]), xytext=(2.2, hr.crashes.max()*0.92), fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2))
for dt_, col in [("Weekday", BLUE), ("Weekend", ORANGE)]:
    s_ = wk[wk.dt==dt_]; ax[1].plot(s_.hour, s_.rate, color=col, lw=2, marker="o", ms=4, label=dt_)
ax[1].set_title("Injury crash rate by hour (%)", fontsize=11); ax[1].set_xlabel("Hour of day"); ax[1].legend()
ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax[1].yaxis.set_major_locator(mtick.MultipleLocator(5))
fig.suptitle("Q3. When crashes happen vs. when they are most likely to injure", fontweight="bold", x=0.01, ha="left")
save(fig, "Q3_hourly_volume_vs_severity")
print("\n" + str(q3_period.to_string(max_rows=25) if hasattr(q3_period, "to_string") else q3_period))


# ### Q4. Which streets/locations have the highest concentration of injury crashes?



SQL["Q4"] = """
SELECT l.street AS intersection, b.borough_name AS borough,
       COUNT(*)                                AS crashes,
       SUM(f.injury_crash)                     AS injury_crashes,
       SUM(f.persons_injured)                  AS persons_injured,
       SUM(f.persons_killed)                   AS persons_killed,
       SUM(f.pedestrians_injured + f.cyclists_injured) AS vulnerable_users_injured,
       ROUND(100.0 * AVG(f.injury_crash), 1)   AS injury_crash_rate_pct,
       SUM(f.severity_index)                   AS total_severity_index,
       DENSE_RANK() OVER (ORDER BY SUM(f.injury_crash) DESC) AS hotspot_rank
FROM fact_crash f
JOIN dim_location l USING (location_key)
JOIN dim_borough  b USING (borough_key)
WHERE l.location_type = 'Intersection'
GROUP BY l.street, b.borough_name
ORDER BY injury_crashes DESC, persons_injured DESC
LIMIT 15"""
q4 = q(SQL["Q4"]); q4.to_csv("results/Q4_top_intersections.csv", index=False)
print("\n" + str(q4.to_string(max_rows=25) if hasattr(q4, "to_string") else q4))




SQL["Q4b_corridors"] = """
-- Corridor view: every crash on a street (as on-street), regardless of cross street
SELECT s.on_street_name AS corridor, COUNT(*) AS crashes, SUM(f.injury_crash) AS injury_crashes,
       SUM(f.persons_injured) AS persons_injured, SUM(f.persons_killed) AS persons_killed,
       ROUND(100.0*AVG(f.injury_crash),1) AS injury_crash_rate_pct
FROM fact_crash f JOIN stg_crash_clean s USING (collision_id)
WHERE s.on_street_name IS NOT NULL
GROUP BY 1 ORDER BY injury_crashes DESC LIMIT 12"""
q4b = q(SQL["Q4b_corridors"]); q4b.to_csv("results/Q4_top_corridors.csv", index=False)
# Concentration: share of injury crashes captured by the top 1% of intersections
conc = q("""WITH x AS (SELECT location_key, SUM(injury_crash) ic FROM fact_crash JOIN dim_location USING(location_key)
            WHERE location_type='Intersection' GROUP BY 1),
            r AS (SELECT ic, NTILE(100) OVER (ORDER BY ic DESC) pct FROM x)
            SELECT (SELECT COUNT(*) FROM x) intersections, ROUND(100.0*SUM(ic) FILTER (WHERE pct=1)/SUM(ic),1) top1pct_share_of_injury_crashes,
                   ROUND(100.0*SUM(ic) FILTER (WHERE pct<=10)/SUM(ic),1) top10pct_share FROM r""")
conc.to_csv("results/Q4_concentration.csv", index=False)
print(conc.to_string(index=False))
print("\n" + str(q4b.to_string(max_rows=25) if hasattr(q4b, "to_string") else q4b))




fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios":[1.15,1]})
o = q4.head(15).iloc[::-1]
lbl = o.intersection.str.title() + "  (" + o.borough.map(BORO) + ")"
ax[0].barh(lbl, o.injury_crashes, color=ORANGE, height=0.62)
for y, val_, pi in zip(lbl, o.injury_crashes, o.persons_injured): ax[0].text(val_, y, f" {val_:.0f}  ({pi:.0f} injured)", va="center", fontsize=7.5, color=INK2)
ax[0].set_xlabel("Injury crashes in 2025"); ax[0].grid(axis="y", visible=False); ax[0].set_xlim(0, o.injury_crashes.max()*1.45)
ax[0].set_title("Top intersections by injury crashes", fontsize=11); ax[0].tick_params(axis="y", labelsize=8)
pts = q("SELECT latitude, longitude FROM fact_crash WHERE injury_crash=1 AND latitude IS NOT NULL")
hb = ax[1].hexbin(pts.longitude, pts.latitude, gridsize=70, cmap=SEQ, mincnt=1, bins="log")
ax[1].set_aspect(1/np.cos(np.radians(40.7))); ax[1].grid(False); ax[1].set_xticks([]); ax[1].set_yticks([])
cb = fig.colorbar(hb, ax=ax[1], shrink=0.75, pad=0.01); cb.set_label("Injury crashes per hex (log scale)")
ax[1].set_title(f"Density of {len(pts):,} geocoded injury crashes", fontsize=11)
fig.suptitle("Q4. Where injury crashes concentrate, NYC 2025", fontweight="bold", x=0.01, ha="left")
save(fig, "Q4_hotspots")


# ### Q5. What are the most common contributing factors, and how do they differ across boroughs?



SQL["Q5"] = """
-- distinct factor per crash (positions 1-5) via the bridge table; 'Not Reported' excluded from the denominator
WITH cf AS (
  SELECT DISTINCT br.collision_id, d.factor_name, d.factor_group
  FROM bridge_crash_factor br JOIN dim_contributing_factor d USING (factor_key)
  WHERE d.factor_group <> 'Not Reported'),
x AS (
  SELECT b.borough_name AS borough, cf.factor_name, COUNT(*) AS crashes
  FROM cf JOIN fact_crash f USING (collision_id) JOIN dim_location l USING (location_key) JOIN dim_borough b USING (borough_key)
  WHERE b.borough_name <> 'Unknown' GROUP BY ALL)
SELECT borough, factor_name, crashes,
       ROUND(100.0 * crashes / SUM(crashes) OVER (PARTITION BY borough), 1) AS pct_of_borough_factor_mentions,
       RANK() OVER (PARTITION BY borough ORDER BY crashes DESC) AS rank_in_borough
FROM x
ORDER BY borough, rank_in_borough"""
q5 = q(SQL["Q5"]); q5[q5.rank_in_borough<=10].to_csv("results/Q5_factors_by_borough.csv", index=False)

SQL["Q5b_factor_severity"] = """
WITH cf AS (SELECT DISTINCT br.collision_id, d.factor_name FROM bridge_crash_factor br
            JOIN dim_contributing_factor d USING (factor_key) WHERE d.factor_group <> 'Not Reported')
SELECT cf.factor_name, COUNT(*) AS crashes, ROUND(100.0*AVG(f.injury_crash),1) AS injury_crash_rate_pct,
       SUM(f.persons_killed) AS killed, ROUND(1000.0*SUM(f.persons_killed)/COUNT(*),2) AS deaths_per_1000_crashes,
       ROUND(AVG(f.severity_index),3) AS si_per_crash
FROM cf JOIN fact_crash f USING (collision_id)
GROUP BY 1 HAVING COUNT(*) >= 300 ORDER BY crashes DESC"""
q5b = q(SQL["Q5b_factor_severity"]); q5b.to_csv("results/Q5_factor_severity.csv", index=False)
q5b.head(15)




top_f = q5b.head(10).factor_name.tolist()
hm5 = q5[q5.factor_name.isin(top_f)].pivot_table(index="factor_name", columns="borough", values="pct_of_borough_factor_mentions").reindex(top_f)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios":[1.05,1]})
im = ax[0].imshow(hm5.values, cmap=SEQ, aspect="auto")
ax[0].set_xticks(range(hm5.shape[1])); ax[0].set_xticklabels(hm5.columns, rotation=20, ha="right")
ax[0].set_yticks(range(hm5.shape[0])); ax[0].set_yticklabels(hm5.index, fontsize=8.5); ax[0].grid(False)
for i in range(hm5.shape[0]):
    for j in range(hm5.shape[1]):
        val_ = hm5.values[i, j]
        ax[0].text(j, i, "–" if np.isnan(val_) else f"{val_:.1f}%", ha="center", va="center", fontsize=7.5,
                   color="white" if val_ > np.nanmax(hm5.values)*0.6 else INK)
ax[0].set_title("Share of reported factor mentions within each borough", fontsize=10.5)
o = q5b.head(10).sort_values("injury_crash_rate_pct")
ax[1].barh(o.factor_name, o.injury_crash_rate_pct, color=ORANGE, height=0.6)
for y, val_ in zip(o.factor_name, o.injury_crash_rate_pct): ax[1].text(val_, y, f" {val_:.0f}%", va="center", fontsize=8, color=INK2)
ax[1].axvline(100*q("select avg(injury_crash) a from fact_crash").a[0], color=INK2, ls="--", lw=1)
ax[1].text(100*q("select avg(injury_crash) a from fact_crash").a[0], len(o)-0.45, " citywide avg 43.7%", fontsize=7.5, color=INK2)
ax[1].set_xlabel("Injury crash rate (%)"); ax[1].grid(axis="y", visible=False); ax[1].tick_params(axis="y", labelsize=8.5)
ax[1].set_title("Injury crash rate for the 10 most common factors", fontsize=10.5)
fig.suptitle("Q5. Contributing factors – frequency by borough and severity", fontweight="bold", x=0.01, ha="left")
save(fig, "Q5_factors")




# Data-quality finding surfaced while answering Q5: factor reporting changed sharply in April 2025
SQL["Q5c_reporting_gap"] = """
SELECT d.month, d.month_name,
       ROUND(100.0*AVG(CASE WHEN fac.factor_name='Does Not Apply' THEN 1 ELSE 0 END),1) AS pct_does_not_apply,
       ROUND(100.0*AVG(CASE WHEN fac.factor_name='Unspecified' THEN 1 ELSE 0 END),1)    AS pct_unspecified,
       ROUND(100.0*AVG(CASE WHEN fac.factor_group<>'Not Reported' THEN 1 ELSE 0 END),1) AS pct_specific_factor
FROM fact_crash f JOIN dim_date d USING (date_key)
LEFT JOIN bridge_crash_factor br ON br.collision_id=f.collision_id AND br.factor_position=1
LEFT JOIN dim_contributing_factor fac ON fac.factor_key=br.factor_key
GROUP BY ALL ORDER BY d.month"""
q5c = q(SQL["Q5c_reporting_gap"]); q5c.to_csv("results/Q5_reporting_gap.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(q5c.month_name, q5c.pct_specific_factor, color=BLUE, marker="o", lw=2, label="Specific factor recorded")
ax.plot(q5c.month_name, q5c.pct_does_not_apply, color=ORANGE, marker="o", lw=2, label="'Does Not Apply'")
ax.plot(q5c.month_name, q5c.pct_unspecified, color=AQUA, marker="o", lw=2, label="'Unspecified'")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax.set_ylabel("% of crashes (factor 1)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12)); ax.set_title("Q5 (data quality). Contributing-factor reporting by month, NYC 2025")
save(fig, "Q5_reporting_gap")
print("\n" + str(q5c.to_string(max_rows=25) if hasattr(q5c, "to_string") else q5c))


# ### Q6. Which vehicle types are involved in the most injury-related accidents?



SQL["Q6"] = """
WITH veh AS (
  SELECT t.vehicle_type_name AS vehicle_type, v.vehicle_id, v.collision_id, f.injury_crash, f.persons_killed
  FROM fact_vehicle v JOIN dim_vehicle_type t USING (vehicle_type_key) JOIN fact_crash f USING (collision_id)),
riders AS (   -- people travelling in/on that vehicle (Person.vehicle_id -> Vehicle.unique_id)
  SELECT t.vehicle_type_name AS vehicle_type, COUNT(*) AS persons_on_vehicle,
         SUM(CASE WHEN i.injury_status IN ('Injured','Killed') THEN 1 ELSE 0 END) AS persons_on_vehicle_harmed,
         SUM(CASE WHEN i.injury_status = 'Killed' THEN 1 ELSE 0 END) AS persons_on_vehicle_killed
  FROM fact_person p JOIN fact_vehicle v ON v.vehicle_id = p.vehicle_id
  JOIN dim_vehicle_type t USING (vehicle_type_key) JOIN dim_injury_status i USING (injury_status_key)
  GROUP BY 1)
SELECT veh.vehicle_type,
       COUNT(*)                                   AS vehicles_involved,
       SUM(veh.injury_crash)                      AS injury_crashes_involved,
       ROUND(100.0 * AVG(veh.injury_crash), 1)    AS injury_crash_rate_pct,
       r.persons_on_vehicle,
       ROUND(100.0 * r.persons_on_vehicle_harmed / r.persons_on_vehicle, 1) AS occupant_injury_rate_pct,
       r.persons_on_vehicle_killed                AS occupants_killed,
       RANK() OVER (ORDER BY SUM(veh.injury_crash) DESC) AS rank_by_injury_crashes
FROM veh LEFT JOIN riders r USING (vehicle_type)
GROUP BY veh.vehicle_type, r.persons_on_vehicle, r.persons_on_vehicle_harmed, r.persons_on_vehicle_killed
ORDER BY injury_crashes_involved DESC"""
q6 = q(SQL["Q6"]); q6.to_csv("results/Q6_vehicle_types.csv", index=False)
print("\n" + str(q6.to_string(max_rows=25) if hasattr(q6, "to_string") else q6))




o = q6[~q6.vehicle_type.isin(["Unknown","Other"])]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=False)
a = o.sort_values("injury_crashes_involved")
ax[0].barh(a.vehicle_type, a.injury_crashes_involved, color=BLUE, height=0.6)
for y, val_ in zip(a.vehicle_type, a.injury_crashes_involved): ax[0].text(val_, y, f" {val_:,.0f}", va="center", fontsize=8, color=INK2)
ax[0].set_xlabel("Injury crashes the vehicle type was involved in"); ax[0].grid(axis="y", visible=False)
ax[0].set_xlim(0, a.injury_crashes_involved.max()*1.18); ax[0].xaxis.set_major_formatter(mtick.FuncFormatter(lambda x_, _: f"{x_:,.0f}")); ax[0].set_title("Volume: total injury crashes", fontsize=10.5)
b_ = o.sort_values("occupant_injury_rate_pct")
cols = [ORANGE if t in ("Motorcycle / Moped","E-Bike","Bicycle","E-Scooter / Scooter") else "#b9b8b2" for t in b_.vehicle_type]
ax[1].barh(b_.vehicle_type, b_.occupant_injury_rate_pct, color=cols, height=0.6)
for y, val_ in zip(b_.vehicle_type, b_.occupant_injury_rate_pct): ax[1].text(val_, y, f" {val_:.0f}%", va="center", fontsize=8, color=INK2)
ax[1].set_xlabel("% of people riding in/on this vehicle who were injured or killed"); ax[1].grid(axis="y", visible=False)
ax[1].set_xlim(0, 100); ax[1].set_title("Risk: rider/occupant injury rate (orange = two-wheelers)", fontsize=10.5)
fig.suptitle("Q6. Vehicle types – injury volume vs. injury risk, NYC 2025", fontweight="bold", x=0.01, ha="left")
save(fig, "Q6_vehicle_types")


# ### Q7. How do pedestrian, cyclist and motorist injuries compare across boroughs?



SQL["Q7"] = """
SELECT b.borough_name AS borough, COUNT(*) AS crashes,
       SUM(f.pedestrians_injured) AS pedestrians_injured, SUM(f.cyclists_injured) AS cyclists_injured,
       SUM(f.motorists_injured)   AS motorists_injured,
       SUM(f.pedestrians_killed)  AS pedestrians_killed,  SUM(f.cyclists_killed)  AS cyclists_killed,
       SUM(f.motorists_killed)    AS motorists_killed,
       ROUND(100.0*SUM(f.pedestrians_injured)/COUNT(*),1) AS ped_inj_per_100_crashes,
       ROUND(100.0*SUM(f.cyclists_injured)/COUNT(*),1)    AS cyc_inj_per_100_crashes,
       ROUND(100.0*SUM(f.motorists_injured)/COUNT(*),1)   AS mot_inj_per_100_crashes,
       ROUND(100.0*(SUM(f.pedestrians_injured)+SUM(f.cyclists_injured)) /
             NULLIF(SUM(f.pedestrians_injured+f.cyclists_injured+f.motorists_injured),0),1) AS vulnerable_share_pct
FROM fact_crash f JOIN dim_location l USING (location_key) JOIN dim_borough b USING (borough_key)
WHERE b.borough_name <> 'Unknown'
GROUP BY 1 ORDER BY vulnerable_share_pct DESC"""
q7 = q(SQL["Q7"]); q7.to_csv("results/Q7_road_users_by_borough.csv", index=False)
print("\n" + str(q7.to_string(max_rows=25) if hasattr(q7, "to_string") else q7))




o = q7.set_index("borough")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
x = np.arange(len(o)); w = 0.26
for k, (col, lab, colr) in enumerate([("ped_inj_per_100_crashes","Pedestrians",ORANGE),("cyc_inj_per_100_crashes","Cyclists",AQUA),("mot_inj_per_100_crashes","Motorists",BLUE)]):
    ax[0].bar(x+(k-1)*w, o[col], w-0.02, color=colr, label=lab)
ax[0].set_xticks(x); ax[0].set_xticklabels(o.index); ax[0].set_ylabel("Injuries per 100 crashes"); ax[0].legend(ncol=3, loc="upper right")
ax[0].set_title("Injury rate by road-user type", fontsize=10.5); ax[0].set_ylim(0, o.mot_inj_per_100_crashes.max()*1.25)
tot = o[["pedestrians_injured","cyclists_injured","motorists_injured"]]; sh = tot.div(tot.sum(1), axis=0)*100
left = np.zeros(len(sh))
for col, lab, colr in [("pedestrians_injured","Pedestrians",ORANGE),("cyclists_injured","Cyclists",AQUA),("motorists_injured","Motorists",BLUE)]:
    ax[1].barh(sh.index, sh[col], left=left, color=colr, height=0.6, label=lab, edgecolor="white", linewidth=1.5)
    for y, l_, v_ in zip(sh.index, left, sh[col]):
        if v_ >= 5: ax[1].text(l_+v_/2, y, f"{v_:.0f}%", ha="center", va="center", fontsize=8, color="white")
    left += sh[col].values
ax[1].invert_yaxis(); ax[1].set_xlim(0,100); ax[1].xaxis.set_major_formatter(mtick.PercentFormatter()); ax[1].grid(axis="y", visible=False)
ax[1].set_title("Composition of injured road users", fontsize=10.5); ax[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5,-0.25))
fig.suptitle("Q7. Pedestrian, cyclist and motorist injuries by borough, NYC 2025", fontweight="bold", x=0.01, ha="left")
save(fig, "Q7_road_users")


# ### Q8. How do injury outcomes differ by person type and age group?



SQL["Q8"] = """
SELECT pt.person_type_name AS person_type, p.age_group,
       COUNT(*) AS persons,
       SUM(CASE WHEN i.injury_status='Injured' THEN 1 ELSE 0 END) AS injured,
       SUM(CASE WHEN i.injury_status='Killed'  THEN 1 ELSE 0 END) AS killed,
       ROUND(100.0*AVG(CASE WHEN i.injury_status IN ('Injured','Killed') THEN 1 ELSE 0 END),1) AS injury_rate_pct,
       ROUND(10000.0*AVG(CASE WHEN i.injury_status='Killed' THEN 1 ELSE 0 END),1) AS deaths_per_10k_persons
FROM fact_person p JOIN dim_person_type pt USING (person_type_key) JOIN dim_injury_status i USING (injury_status_key)
GROUP BY ALL ORDER BY person_type, age_group"""
q8 = q(SQL["Q8"]); q8.to_csv("results/Q8_person_type_age.csv", index=False)
q8_type = q("""SELECT pt.person_type_name person_type, COUNT(*) persons,
               ROUND(100*AVG(CASE WHEN injury_status IN ('Injured','Killed') THEN 1 ELSE 0 END),1) injury_rate_pct,
               SUM(CASE WHEN injury_status='Killed' THEN 1 ELSE 0 END) killed,
               ROUND(10000*AVG(CASE WHEN injury_status='Killed' THEN 1 ELSE 0 END),1) deaths_per_10k
               FROM fact_person JOIN dim_person_type pt USING(person_type_key) JOIN dim_injury_status USING(injury_status_key)
               GROUP BY 1 ORDER BY injury_rate_pct DESC""")
q8_type.to_csv("results/Q8_person_type.csv", index=False)
print("\n" + str(q8_type.to_string(max_rows=25) if hasattr(q8_type, "to_string") else q8_type))




ages = ["0-17","18-24","25-34","35-44","45-54","55-64","65-74","75+"]
types = ["Pedestrian","Bicyclist","Other Motorized","Occupant"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for t_, colr in zip(types, [ORANGE, AQUA, VIOLET, BLUE]):
    s_ = q8[(q8.person_type==t_) & q8.age_group.isin(ages)].set_index("age_group").reindex(ages)
    ax[0].plot(ages, s_.injury_rate_pct, marker="o", lw=2, color=colr, label=t_)
ax[0].set_ylabel("Injured or killed (%)"); ax[0].set_xlabel("Age group"); ax[0].legend(ncol=2, loc="center right")
ax[0].yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax[0].set_ylim(0, 105)
ax[0].set_title("Injury rate by person type and age", fontsize=10.5)
d_ = q8[q8.age_group.isin(ages) & q8.person_type.isin(["Pedestrian","Occupant","Bicyclist"])].pivot_table(index="person_type", columns="age_group", values="deaths_per_10k_persons").reindex(columns=ages).reindex(["Pedestrian","Bicyclist","Occupant"])
im = ax[1].imshow(d_.values, cmap=SEQ, aspect="auto")
ax[1].set_xticks(range(len(ages))); ax[1].set_xticklabels(ages); ax[1].set_yticks(range(3)); ax[1].set_yticklabels(d_.index); ax[1].grid(False)
for i in range(d_.shape[0]):
    for j in range(d_.shape[1]):
        val_ = d_.values[i, j]; ax[1].text(j, i, f"{val_:.0f}", ha="center", va="center", fontsize=8.5, color="white" if val_ > np.nanmax(d_.values)*0.55 else INK)
ax[1].set_xlabel("Age group"); ax[1].set_title("Deaths per 10,000 people involved", fontsize=10.5)
fig.suptitle("Q8. Injury outcomes by person type and age group, NYC 2025", fontweight="bold", x=0.01, ha="left")
save(fig, "Q8_person_age")
ped = q8[(q8.person_type=="Pedestrian") & q8.age_group.isin(ages)][["age_group","persons","killed","deaths_per_10k_persons"]]
print("\n" + str(ped.to_string(max_rows=25) if hasattr(ped, "to_string") else ped))


# ### Q9. How do contributing factors differ between vehicle types?



SQL["Q9"] = """
WITH x AS (
  SELECT t.vehicle_type_name AS vehicle_type, d.factor_name, COUNT(*) AS vehicles
  FROM fact_vehicle v JOIN dim_vehicle_type t USING (vehicle_type_key)
  JOIN dim_contributing_factor d ON d.factor_key = v.factor_key_1
  WHERE d.factor_group <> 'Not Reported' AND t.vehicle_type_name NOT IN ('Unknown','Other')
  GROUP BY ALL)
SELECT vehicle_type, factor_name, vehicles,
       ROUND(100.0*vehicles/SUM(vehicles) OVER (PARTITION BY vehicle_type),1) AS pct_of_type,
       RANK() OVER (PARTITION BY vehicle_type ORDER BY vehicles DESC) AS rank_in_type
FROM x ORDER BY vehicle_type, rank_in_type"""
q9 = q(SQL["Q9"]); q9.to_csv("results/Q9_factor_by_vehicle.csv", index=False)
q9[q9.rank_in_type<=2]




top9 = q9.groupby("factor_name").vehicles.sum().sort_values(ascending=False).head(10).index.tolist()
vt = ["Sedan","SUV / Station Wagon","Taxi / Livery","Pick-up / Van","Truck / Commercial","Bus","Emergency Vehicle","Motorcycle / Moped","Bicycle","E-Bike","E-Scooter / Scooter"]
hm9 = q9[q9.factor_name.isin(top9)].pivot_table(index="factor_name", columns="vehicle_type", values="pct_of_type").reindex(top9).reindex(columns=vt)
fig, ax = plt.subplots(figsize=(13, 5))
im = ax.imshow(hm9.values, cmap=SEQ, aspect="auto")
ax.set_xticks(range(len(vt))); ax.set_xticklabels(vt, rotation=25, ha="right"); ax.set_yticks(range(len(top9))); ax.set_yticklabels(top9); ax.grid(False)
for i in range(hm9.shape[0]):
    for j in range(hm9.shape[1]):
        val_ = hm9.values[i, j]
        ax.text(j, i, "–" if np.isnan(val_) else f"{val_:.0f}%", ha="center", va="center", fontsize=8, color="white" if (not np.isnan(val_) and val_ > np.nanmax(hm9.values)*0.6) else INK)
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("% of that vehicle type's reported factors")
ax.set_title("Q9. Driver/vehicle contributing factor profile by vehicle type, NYC 2025 (column %)")
save(fig, "Q9_factor_by_vehicle")


# ### Q10. Which locations have consistently high numbers of injury crashes throughout 2025?



SQL["Q10"] = """
WITH monthly AS (
  SELECT f.location_key, d.month, SUM(f.injury_crash) AS injury_crashes, SUM(f.persons_injured) AS injured
  FROM fact_crash f JOIN dim_date d USING (date_key)
  GROUP BY 1, 2),
loc AS (
  SELECT m.location_key,
         COUNT(DISTINCT m.month) FILTER (WHERE m.injury_crashes >= 1) AS persistence_score,
         SUM(m.injury_crashes) AS injury_crashes, SUM(m.injured) AS persons_injured,
         ROUND(STDDEV_POP(m.injury_crashes), 2) AS monthly_std
  FROM monthly m GROUP BY 1)
SELECT l.street AS intersection, b.borough_name AS borough, loc.persistence_score,
       loc.injury_crashes, loc.persons_injured, loc.monthly_std, l.latitude, l.longitude
FROM loc JOIN dim_location l USING (location_key) JOIN dim_borough b USING (borough_key)
WHERE l.location_type = 'Intersection'
ORDER BY persistence_score DESC, injury_crashes DESC"""
q10_all = q(SQL["Q10"])
q10 = q10_all[q10_all.persistence_score >= 6]
q10.to_csv("results/Q10_persistent_locations.csv", index=False)
dist10 = q10_all.persistence_score.value_counts().sort_index().rename("intersections").to_frame()
dist10.to_csv("results/Q10_persistence_distribution.csv")
q10.head(15)




fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios":[1,1.25]})
d = dist10[dist10.index >= 1]
ax[0].bar(d.index, d.intersections, color=[ORANGE if s >= 6 else BLUE for s in d.index], width=0.7)
ax[0].set_yscale("log"); ax[0].set_ylim(1, 20000); ax[0].set_xticks(range(1,13)); ax[0].set_xlabel("Persistence score (months with ≥1 injury crash)")
ax[0].set_ylabel("Intersections (log scale)"); ax[0].set_title("Most intersections have a one-off injury crash", fontsize=10.5)
for x_, y_ in zip(d.index, d.intersections): ax[0].text(x_, y_*1.12, f"{y_:,}", ha="center", fontsize=7.5, color=INK2)
o = q10.head(12).iloc[::-1]
lbl = o.intersection.str.title() + "  (" + o.borough.map(BORO) + ")"
ax[1].barh(lbl, o.persistence_score, color=ORANGE, height=0.6)
for y, s_, ic in zip(lbl, o.persistence_score, o.injury_crashes): ax[1].text(s_, y, f" {s_}/12 months · {ic:.0f} injury crashes", va="center", fontsize=7.5, color=INK2)
ax[1].set_xlim(0, 17); ax[1].set_xticks(range(0,13,2)); ax[1].grid(axis="y", visible=False); ax[1].tick_params(axis="y", labelsize=8)
ax[1].set_title("Most persistent injury intersections", fontsize=10.5); ax[1].set_xlabel("Persistence score")
fig.suptitle("Q10. Locations with consistently recurring injury crashes, NYC 2025", fontweight="bold", x=0.01, ha="left")
save(fig, "Q10_persistence")
big = q10_all[q10_all.injury_crashes >= 5]
rho, p_r = stats.spearmanr(big.persistence_score, big.injury_crashes)
print(f"Spearman ρ (persistence vs total injury crashes, {len(big)} intersections with ≥5 injury crashes) = {rho:.2f}, p = {p_r:.1e}")
print(f"Intersections with persistence ≥ 6: {len(q10)} of {len(q10_all):,}; they hold {q10.injury_crashes.sum():,.0f} injury crashes "
      f"({100*q10.injury_crashes.sum()/q10_all.injury_crashes.sum():.1f}% of all intersection injury crashes)")
overlap = len(set(q4.intersection) & set(q10.head(15).intersection))
print(f"Overlap between Q4 top-15 volume hotspots and Q10 top-15 persistent locations: {overlap}")


# ## Final summary KPIs and export of the analytical SQL



kpi = q("""SELECT COUNT(*) crashes, SUM(injury_crash) injury_crashes, ROUND(100*AVG(injury_crash),1) injury_crash_rate_pct,
           SUM(persons_injured) persons_injured, SUM(persons_killed) persons_killed, SUM(severity_index) total_severity_index
           FROM fact_crash""")
kpi.to_csv("results/summary_kpis.csv", index=False)
with open("queries.sql", "w") as fh:
    fh.write("-- RoadSafe D3 – analytical SQL (DuckDB dialect). Run after roadsafe_pipeline.ipynb builds the star schema.\n\n")
    for k_, s_ in SQL.items(): fh.write(f"-- ===== {k_} =====\n{s_.strip()};\n\n")
con.sql("DROP TABLE IF EXISTS loc_stage")
con.close()
print("\n" + str(kpi.to_string(max_rows=25) if hasattr(kpi, "to_string") else kpi))



print("\nDone. Results are in", os.path.join(PROJECT, "results"), "and charts in", os.path.join(PROJECT, "figures"))

# ---------- open the interactive dashboard ----------
# ---------- open the interactive dashboard ----------
import webbrowser

LIVE_URL = "https://github.io"
TARGET_NAMES = {"roadsafe_dashboard.html", "index.html"}

dash = None
for cand in [
    os.path.join(PROJECT, "dashboard", "roadsafe_dashboard.html"),
    os.path.join(PROJECT, "roadsafe_dashboard.html"),
]:
    if os.path.isfile(cand):
        dash = cand
        break

if dash is None:
    for dirpath, _, filenames in os.walk(PROJECT):
        for fname in filenames:
            if fname.lower() in TARGET_NAMES:
                dash = os.path.join(dirpath, fname)
                break
        if dash:
            break

if dash:
    print("Opening the local dashboard in your browser:", dash)
    webbrowser.open("file:///" + os.path.abspath(dash).replace("\\", "/"))
else:
    print("Local dashboard file not found. Opening live GitHub Pages dashboard:", LIVE_URL)
    webbrowser.open(LIVE_URL)


