"""Download CDC PLACES county-level estimates (age-adjusted prevalence) via the Socrata API."""
import requests, pandas as pd
MEAS = ["DIABETES", "OBESITY", "CSMOKING", "LPA", "ACCESS2", "CHECKUP", "BPHIGH", "DEPRESSION", "SLEEP", "BINGE", "CHD", "COPD"]
rows = []
for m in MEAS:
    r = requests.get("https://data.cdc.gov/resource/swc5-untb.json", params={"$limit": 5000, "measureid": m, "datavaluetypeid": "AgeAdjPrv"}, timeout=120)
    r.raise_for_status()
    for x in r.json():
        g = x.get("geolocation", {}).get("coordinates", [None, None])
        rows.append({"fips": x["locationid"], "county": x.get("locationname"), "state": x.get("stateabbr"), "measure": m, "year": x["year"],
                     "value": float(x["data_value"]) if x.get("data_value") else None, "lon": g[0], "lat": g[1], "pop": x.get("totalpopulation")})
    print(m, len(rows))
pd.DataFrame(rows).to_csv("data/places_county.csv", index=False)
