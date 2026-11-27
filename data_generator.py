# data_generator.py
import pandas as pd
import numpy as np

CSV_PATH = "smart_grid_data.csv"

def main():
    df = pd.read_csv(CSV_PATH)

    # Helper to add a column only if it doesn't exist
    def maybe_add(col_name, generator):
        if col_name not in df.columns:
            df[col_name] = generator(len(df))

    # Synthetic weather / grid features bounded to physical / Gym observation limits
    maybe_add('temperature',      lambda n: np.clip(np.random.normal(25.0, 5.0, n), 0.0, 40.0))    # °C
    maybe_add('wind_speed',       lambda n: np.clip(np.random.normal(5.0, 2.0, n), 0.0, 30.0))     # m/s
    maybe_add('voltage',          lambda n: np.clip(np.random.normal(1.0, 0.03, n), 0.90, 1.10))   # p.u.
    maybe_add('frequency',        lambda n: np.clip(np.random.normal(50.0, 0.3, n), 49.0, 51.0))   # Hz
    maybe_add('carbon_intensity', lambda n: np.clip(np.random.normal(300.0, 100.0, n), 0.0, 1000.0))# gCO₂/kWh

    # Save back (overwrites original)
    df.to_csv(CSV_PATH, index=False)
    print(f"Enriched CSV saved to {CSV_PATH}")
    print("Columns now:", df.columns.tolist())

if __name__ == "__main__":
    main()