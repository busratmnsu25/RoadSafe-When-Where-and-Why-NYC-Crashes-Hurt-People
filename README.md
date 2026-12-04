# RoadSafe Atlas | NYC Traffic Collisions (2025)

**RoadSafe Atlas** is an interactive data visualization dashboard analyzing **when, where, and why New York City traffic collisions hurt people** in 2025. Built for **CIS 444/544 (Group 01)** using NYC Open Data, the dashboard explores **547,729 source records** (85,559 collisions, 170,045 vehicles, and 292,125 people) across all five boroughs.

---

## Key Features & Views

* **Overview & Interactive NYC Collision Atlas:** Filter collisions dynamically by borough, month, day of week, hour, and injury outcome (`All`, `Injury`, `Fatal`), or animate trends across the year. View spatial patterns via collision density, individual points, and persistent annual intersections.
* **Time Patterns:** Analyze monthly trends, hourly clock/bar distributions, and day-by-hour heatmaps—comparing peak crash hours against fatality rates.
* **Geographic Hotspots:** Compare collision volume and injury crash rates across the five boroughs and pinpoint top repeat injury intersections.
* **Factors & Vehicles:** Examine the most common contributing factors, vehicle types involved in injury crashes, and factor profiles broken down by borough and vehicle category.
* **Injury Outcomes:** Break down injuries and death risks across pedestrians, cyclists, motorists, and age groups.
* **Side-by-Side Comparison:** Compare any two selections (by borough, month, day of week, or weekday vs. weekend) across all crash and injury outcomes.
* **Ten Business Questions:** Dedicated analytical views answering 10 core road-safety questions with independent time, day, month, and borough filters.

---

## Data & Methodology

1. **Extract:** Sourced from **NYC Open Data (2025)** across three relational tables: Collisions (85,559), Vehicles (170,045), and Persons (292,125).
2. **Prepare:** Standardized text, dates, and numeric fields, imputed missing borough values via nearest-geocoded-crash matching, and generated analytical SQL exports (`roadsafe_pipeline.ipynb`).
3. **Validate:** Performed reconciliation checks across record counts and injury totals.
4. **Interpret:** Reported metrics reflect observed collision counts and severity rather than exposure-adjusted traffic risk.

---

## How to Use

1. Clone or download this repository.
2. Open `index.html` in a modern web browser (or serve the folder locally using VS Code Live Server or `python -m http.server`).
