import numpy as np
import pandas as pd
import os
import argparse

def generate_paths(S0, K, r, sigma, T, M, N, seed):
    dt = T / M

    np.random.seed(seed)
    Z = np.random.standard_normal((M, N))
    growth = np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)

    S = np.zeros((M + 1, N))
    S[0] = S0

    for t in range(1, M + 1):
        S[t] = S[t-1] * growth[t-1]

    df = pd.DataFrame(S)
    df.insert(0, "time_step", np.arange(M + 1))

    # duplicate params
    df["S0"] = S0
    df["K"] = K
    df["r"] = r
    df["sigma"] = sigma
    df["T"] = T
    df["M"] = M
    df["N"] = N

    return df

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--S0", type=float, default=36)
    parser.add_argument("--K", type=float, default=40)
    parser.add_argument("--r", type=float, default=0.06)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--M", type=int, default=50)
    parser.add_argument("--N", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    df = generate_paths(
        args.S0, args.K, args.r, args.sigma,
        args.T, args.M, args.N, args.seed
    )

    os.makedirs("paths", exist_ok=True)

    fname = f"paths/gbm_S0_{args.S0}_K_{args.K}_r_{args.r}_sigma_{args.sigma}_T_{args.T}_M_{args.M}_N_{args.N}.csv"
    df.to_csv(fname, index=False)

    print(fname)

if __name__ == "__main__":
    main()