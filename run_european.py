import os
import numpy as np
import pandas as pd
from scipy.stats import norm


PATHS_DIR = "paths"
SAVE_DIR = "eu_prices"

os.makedirs(SAVE_DIR, exist_ok=True)


# =========================
# Black-Scholes function
# =========================
def black_scholes(S0, K, r, sigma, T, option_type="call"):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


# =========================
# Process one file
# =========================
def process_file(filepath):
    df = pd.read_csv(filepath)

    params = {
        "S0": df["S0"].iloc[0],
        "K": df["K"].iloc[0],
        "r": df["r"].iloc[0],
        "sigma": df["sigma"].iloc[0],
        "T": df["T"].iloc[0],
        "M": int(df["M"].iloc[0]),
        "N": int(df["N"].iloc[0]),
    }

    call_price = black_scholes(
        params["S0"], params["K"], params["r"],
        params["sigma"], params["T"], "call"
    )

    put_price = black_scholes(
        params["S0"], params["K"], params["r"],
        params["sigma"], params["T"], "put"
    )

    return params, call_price, put_price


# =========================
# Main
# =========================
def main():
    files = [f for f in os.listdir(PATHS_DIR) if f.endswith(".csv")]

    rows = []

    for f in files:
        print(f"Processing: {f}")
        filepath = os.path.join(PATHS_DIR, f)

        params, call_price, put_price = process_file(filepath)

        rows.append({
            **params,
            "bs_call_price": call_price,
            "bs_put_price": put_price
        })

    df = pd.DataFrame(rows)

    save_path = os.path.join(SAVE_DIR, "bs_summary.csv")
    df.to_csv(save_path, index=False)

    print(f"\nSaved: {save_path}")


if __name__ == "__main__":
    main()