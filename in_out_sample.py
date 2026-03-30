import os
import numpy as np
import pandas as pd
import pickle
import argparse

from generate_paths import generate_paths


# Extract boundary from LSM result
def extract_boundary(S, exercise):
    M = S.shape[0] - 1
    boundary = []

    for t in range(1, M):
        ex = exercise[t]
        if np.any(ex):
            boundary.append(np.max(S[t][ex]))
        else:
            boundary.append(np.nan)

    return np.array(boundary)


# Apply policy to new paths
def evaluate_policy(S, K, r, T, boundary):
    M, N = S.shape[0] - 1, S.shape[1]
    dt = T / M
    discount = np.exp(-r * dt)

    payoff = lambda x: np.maximum(K - x, 0)

    V = payoff(S[-1])

    for t in range(M-1, 0, -1):
        St = S[t]
        V_new = np.zeros_like(V)

        b = boundary[t-1]  # boundary indexed from 1..M-1

        if not np.isnan(b):
            exercise = St <= b
        else:
            exercise = np.zeros_like(St, dtype=bool)

        # exercise
        V_new[exercise] = payoff(St[exercise])

        # continue
        V_new[~exercise] = V[~exercise] * discount

        V = V_new

    V0 = np.mean(V * discount)
    return V0


# Load training result
def load_lsm_result(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    return data


# Main
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--S0", type=float, default=36.0)
    parser.add_argument("--K", type=float, default=40.0)
    parser.add_argument("--r", type=float, default=0.06)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--M", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    SAVE_DIR = "in_out_exp"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Step 1: generate NEW paths (fixed N=50000)
    N_new = 50000

    S_new = generate_paths(
        args.S0, args.K, args.r, args.sigma,
        args.T, args.M, N_new, args.seed
    )
    S_new = np.array(S_new) 

    # Step 2: load trained policies
    base_dir = "lsm_results_alpha_0.0_basis_4/detailed"

    Ns = [2000, 5000, 10000, 50000]

    results = []

    for N_train in Ns:
        fname = f"put_gbm_S0_{args.S0}_K_{args.K}_r_{args.r}_sigma_{args.sigma}_T_{args.T}_M_{args.M}_N_{N_train}.pkl"
        pkl_path = os.path.join(base_dir, fname)

        if not os.path.exists(pkl_path):
            print(f"Missing: {fname}")
            continue

        print(f"Processing policy from N={N_train}")

        data = load_lsm_result(pkl_path)

        exercise = data["exercise"]
        V0_in_sample = data["price"]

        # load original paths (needed for boundary extraction)
        csv_name = fname.replace("put_", "").replace(".pkl", ".csv")
        df = pd.read_csv(f"paths/{csv_name}")

        path_cols = [c for c in df.columns if c not in
                     ["time_step","S0","K","r","sigma","T","M","N"]]

        S_train = df[path_cols].values

        # extract boundary
        boundary = extract_boundary(S_train, exercise)

        # Step 3: evaluate on NEW paths
        V0_out_sample = evaluate_policy(
            S_new, args.K, args.r, args.T, boundary
        )

        results.append({
            "N_train": N_train,
            "V0_in_sample": V0_in_sample,
            "V0_out_sample": V0_out_sample
        })

    # Save results
    df_out = pd.DataFrame(results)

    save_path = os.path.join(SAVE_DIR, "in_out_comparison.csv")
    df_out.to_csv(save_path, index=False)

    print("\nSaved:", save_path)
    print(df_out)


if __name__ == "__main__":
    main()