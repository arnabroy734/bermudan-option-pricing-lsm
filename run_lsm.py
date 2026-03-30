import os
import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import Ridge
import argparse
from sklearn.preprocessing import StandardScaler


PATHS_DIR = "paths"
RESULTS_BASE_DIR = "lsm_results"


# =========================
# LSM Core
# =========================
def lsm_price(S, K, r, T, option_type, alpha=0.0, basis = 2):
    M, N = S.shape[0] - 1, S.shape[1]
    dt = T / M
    discount = np.exp(-r * dt)

    if option_type == "call":
        payoff = lambda x: np.maximum(x - K, 0)
        itm_fn = lambda x: x > K
    else:
        payoff = lambda x: np.maximum(K - x, 0)
        itm_fn = lambda x: x < K

    V = payoff(S[-1])

    exercise_matrix = np.zeros((M+1, N), dtype=bool)
    tau = np.full(N, M)

    for t in range(M-1, 0, -1):
        St = S[t]
        itm = itm_fn(St)

        V_new = np.zeros_like(V)

        if np.any(itm):
            X = St[itm]
            Y = V[itm] * discount

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X.reshape((-1,1)))
            X_scaled = X_scaled.flatten()
            if basis == 1:
                A = np.vstack([np.ones_like(X_scaled), X_scaled]).T
            elif basis == 2: 
                A = np.vstack([np.ones_like(X_scaled), X_scaled, X_scaled**2]).T
            elif basis == 3: 
                A = np.vstack([np.ones_like(X_scaled), X_scaled, X_scaled**2, X_scaled**3]).T
            elif basis == 4: 
                A = np.vstack([np.ones_like(X_scaled), X_scaled, X_scaled**2, X_scaled**3, X_scaled**4]).T


            model = Ridge(alpha=alpha, fit_intercept=False)
            model.fit(A, Y)

            continuation = model.predict(A)
            immediate = payoff(X)

            exercise = immediate > continuation

            # store decisions
            exercise_matrix[t, itm] = exercise

            # update tau only first time
            ex_idx = np.where(itm)[0][exercise]
            tau[ex_idx] = np.minimum(tau[ex_idx], t)

            V_new[itm] = np.where(exercise, immediate, Y)

        # OTM → continue
        V_new[~itm] = V[~itm] * discount

        V = V_new

    V0_paths = V * discount
    price = np.mean(V0_paths)

    return price, V0_paths, tau, exercise_matrix


# =========================
# Load paths
# =========================
def load_paths(filepath):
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

    path_cols = [c for c in df.columns if c not in
                 ["time_step", "S0", "K", "r", "sigma", "T", "M", "N"]]

    S = df[path_cols].values

    return S, params


# =========================
# Save detailed results
# =========================
def save_detailed_results(save_dir, filename, option_type, params, results):
    save_name = f"{option_type}_" + filename.replace(".csv", ".pkl")
    save_path = os.path.join(save_dir, save_name)

    payload = {
        "params": params,
        "option_type": option_type,
        "price": results[0],
        "V0_paths": results[1],
        "tau": results[2],
        "exercise": results[3],
    }

    with open(save_path, "wb") as f:
        pickle.dump(payload, f)


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--basis", type=int, default=2)
    args = parser.parse_args()

    if args.basis not in [1,2,3,4]: 
        raise KeyError("Basis values should line in between [1,4]")

    results_dir = f"{RESULTS_BASE_DIR}_alpha_{args.alpha}_basis_{args.basis}"
    detailed_dir = os.path.join(results_dir, "detailed")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(detailed_dir, exist_ok=True)

    files = [f for f in os.listdir(PATHS_DIR) if f.endswith(".csv")]

    summary_rows = []

    for f in files:
        print(f"Processing: {f}")
        filepath = os.path.join(PATHS_DIR, f)

        S, params = load_paths(filepath)

        # CALL
        call_res = lsm_price(S, params["K"], params["r"], params["T"], "call", args.alpha, args.basis)
        save_detailed_results(detailed_dir, f, "call", params, call_res)

        # PUT
        put_res = lsm_price(S, params["K"], params["r"], params["T"], "put", args.alpha, args.basis)
        save_detailed_results(detailed_dir, f, "put", params, put_res)

        summary_rows.append({
            **params,
            "call_price": call_res[0],
            "put_price": put_res[0],
        })

    df = pd.DataFrame(summary_rows)
    df.to_csv(os.path.join(results_dir, "lsm_summary.csv"), index=False)

    print(f"\nSaved summary + detailed results in: {results_dir}")


if __name__ == "__main__":
    main()