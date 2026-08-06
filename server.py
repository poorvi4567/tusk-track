import http.server
import socketserver
import json
import urllib.parse
import os
import sys

# Ensure matplotlib runs in headless mode
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Add current path to sys.path so we can import our scripts
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

print("Initializing ElephantSense Models (Training on dataset, please wait)...")
import conflict_predictor
import movement_predictor

# Reference cleaned data from movement_predictor
df = movement_predictor.df
region_idx = movement_predictor.region_idx
idx = movement_predictor.idx
REGION_TO_ZONE = movement_predictor.REGION_TO_ZONE

MONTH_TO_NAME = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December"
}
NAME_TO_MONTH = {v: k for k, v in MONTH_TO_NAME.items()}

PORT = int(os.environ.get("PORT", 8080))

class ElephantSenseHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Allow CORS
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        # ── 1. API: INITIALIZATION DATA ──────────────────────────────────────
        if path == "/api/init":
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            estates = sorted(list(conflict_predictor.le_estate.classes_))
            months = list(NAME_TO_MONTH.keys())
            herds = sorted([h for h in df['elephant_id'].unique() if h != "Unknown"])
            # Add "All" and "Unknown" to the top
            herds = ["All", "Unknown"] + herds
            
            # Simple stats to show in dashboard overview
            total_sightings = len(df)
            total_conflicts = int(df['is_conflict'].sum())
            overall_rate = float(df['is_conflict'].mean() * 100)
            
            # Unique background coordinates of all historical sightings
            bg_df = df[['latitude', 'longitude']].drop_duplicates().dropna()
            background_points = bg_df.rename(columns={'latitude': 'lat', 'longitude': 'lng'}).to_dict(orient='records')
            
            response = {
                "estates": estates,
                "months": months,
                "day_night": ["Day", "Night"],
                "herds": herds,
                "stats": {
                    "total_sightings": total_sightings,
                    "total_conflicts": total_conflicts,
                    "overall_rate": f"{overall_rate:.2f}%"
                },
                "background_points": background_points
            }
            self.wfile.write(json.dumps(response).encode('utf-8'))
            return

        # ── 2. API: PREDICT CONFLICT AND MOVEMENT ────────────────────────────
        elif path == "/api/predict":
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()

            estate = query.get('estate', ['Thaimudi'])[0]
            month = query.get('month', ['November'])[0]
            day_night = query.get('day_night', ['Night'])[0]
            herd = query.get('herd', ['Monica Herd'])[0]
            if herd == "Unknown" or herd == "All" or herd == "":
                herd = None

            # Get conflict prediction
            conflict_res = conflict_predictor.predict_conflict(
                estate=estate,
                month=month,
                day_night=day_night,
                year=2024,
                elephant_id=herd
            )

            # Get movement prediction
            movement_df = movement_predictor.predict_movement(
                current_region=estate,
                month=month,
                day_night=day_night,
                year=2024,
                elephant_id=herd,
                top_k=5
            )
            
            movement_res = []
            if not movement_df.empty:
                movement_res = movement_df.to_dict(orient='records')

            response = {
                "conflict": conflict_res,
                "movement": movement_res
            }
            self.wfile.write(json.dumps(response).encode('utf-8'))
            return

        # ── 3. API: DYNAMIC ACTIVITY HEATMAP ──────────────────────────────────
        elif path == "/api/dynamic_map":
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()

            month = query.get('month', ['November'])[0]
            day_night = query.get('day_night', ['Night'])[0]

            m_num = NAME_TO_MONTH.get(month, 11)
            is_n = 1 if day_night == "Night" else 0

            # Filter data
            filtered = df[(df['month'] == m_num) & (df['is_night'] == is_n)]
            if filtered.empty:
                filtered = df[df['month'] == m_num]

            # Format active points for Leaflet map overlay
            points = []
            for _, row in filtered.iterrows():
                if pd.isna(row['latitude']) or pd.isna(row['longitude']):
                    continue
                points.append({
                    "lat": float(row["latitude"]),
                    "lng": float(row["longitude"]),
                    "is_conflict": bool(row["is_conflict"]),
                    "region": str(row["region"]),
                    "elephant_id": str(row["elephant_id"])
                })

            response = {
                "points": points
            }
            self.wfile.write(json.dumps(response).encode('utf-8'))
            return

        # ── 4. STATIC FILE SERVING ───────────────────────────────────────────
        else:
            # Re-map URL `/` to `/static/index.html`
            if path == "/":
                self.path = "/static/index.html"
            elif path.startswith("/charts/"):
                # Serve charts from the root directory
                filename = path.replace("/charts/", "")
                self.path = filename
                return http.server.SimpleHTTPRequestHandler.do_GET(self)

            # Serve files under static directory normally
            return http.server.SimpleHTTPRequestHandler.do_GET(self)

if __name__ == "__main__":
    # Create static directory if it doesn't exist
    os.makedirs("static", exist_ok=True)
    
    # Start server
    handler = ElephantSenseHandler
    # Change port if specified or default to 8080
    with socketserver.TCPServer(("", PORT), handler) as httpd:
        print(f"\n=========================================================")
        print(f"  ElephantSense Dashboard Server running at:")
        print(f"  --> http://localhost:{PORT}")
        print(f"=========================================================\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")
            httpd.shutdown()
