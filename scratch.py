import pandas as pd
from sklearn.cluster import KMeans

df_raw = pd.read_csv("valparai_cleaned.csv", parse_dates=["date"])
df_raw.columns = df_raw.columns.str.strip().str.lower().str.replace(" ","_")
df_raw.rename(columns={"estate":"region","status":"event_type",
                        "day_night":"time_of_day"}, inplace=True)

df = df_raw.copy()
region_coords = df.groupby("region")[["latitude", "longitude"]].median().dropna()
print(f"Total regions with coords: {len(region_coords)} out of {df['region'].nunique()}")

kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
region_coords["zone"] = kmeans.fit_predict(region_coords[["latitude", "longitude"]])
for zone in range(8):
    print(f"Zone {zone}:", region_coords[region_coords["zone"] == zone].index.tolist()[:3], "...")
