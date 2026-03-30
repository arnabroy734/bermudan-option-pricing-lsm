import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import numpy as np


# =========================
# Config
# =========================
PATHS_DIR = "paths"
PLOTS_DIR = "plots/paths"

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 12,
})

# =========================
# Helpers
# =========================
def extract_params(df):
    cols = ["S0", "K", "r", "sigma", "T", "M", "N"]
    params = {}
    for c in cols:
        if c in df.columns:
            params[c] = df[c].iloc[0]
    return params

def plot_single_csv(csv_path, max_paths=50):
    df = pd.read_csv(csv_path)

    # separate path columns
    path_cols = [c for c in df.columns if c not in
                 ["time_step", "S0", "K", "r", "sigma", "T", "M", "N"]]

    params = extract_params(df)

    plt.figure(figsize=(10, 6))

    # plot subset for readability
    for col in path_cols[:max_paths]:
        plt.plot(df["time_step"], df[col], linewidth=1)
    if "K" in params:
        plt.axhline(y=params["K"], linestyle="--", linewidth=2)

    plt.xlabel("Time Step")
    plt.ylabel("Price")

    title = "GBM Paths\n" + ", ".join([f"{k}={v}" for k, v in params.items()])
    plt.title(title)

    # save
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fname = os.path.basename(csv_path).replace(".csv", ".png")
    save_path = os.path.join(PLOTS_DIR, fname)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Saved: {save_path}")

def plot_all_paths():
    if not os.path.exists(PATHS_DIR):
        print("paths/ folder not found")
        return

    files = [f for f in os.listdir(PATHS_DIR) if f.endswith(".csv")]

    if not files:
        print("No CSV files in paths/")
        return

    for f in files:
        plot_single_csv(os.path.join(PATHS_DIR, f))




def compare_eu_lsm(alpha, basis):
    lsm_path = f"lsm_results_alpha_{alpha}_basis_{basis}/lsm_summary.csv"
    bs_path = "eu_prices/bs_summary.csv"

    df_lsm = pd.read_csv(lsm_path)
    df_bs = pd.read_csv(bs_path)

    # merge
    df = pd.merge(df_lsm, df_bs,
                  on=["S0","K","r","sigma","T","M","N"])

    os.makedirs(f"plots/comparison_alpha_{alpha}_basis_{basis}", exist_ok=True)

    def plot_case(x_var, fixed_filters, title_suffix):
        d = df.copy()

        for k, v in fixed_filters.items():
            d = d[d[k] == v]

        d = d.sort_values(x_var)

        for opt in ["call", "put"]:
            plt.figure(figsize=(8,6))

            plt.plot(d[x_var], d[f"{opt}_price"], marker="o", label="Bermudan")
            plt.plot(d[x_var], d[f"bs_{opt}_price"], marker="x", label="European")

            plt.xlabel(x_var)
            plt.ylabel("Price")
            plt.title(f"{opt.upper()} | {title_suffix}")
            plt.legend()
            plt.grid()

            save_path = f"plots/comparison_alpha_{alpha}_basis_{basis}/{opt}_{x_var}.png"
            plt.savefig(save_path)
            plt.close()

            print(f"Saved: {save_path}")

    # =========================
    # 1. Sigma variation
    # =========================
    plot_case(
        x_var="sigma",
        fixed_filters={"r": 0.06, "N": 10000},
        title_suffix="vary sigma"
    )

    # =========================
    # 2. Interest rate variation
    # =========================
    plot_case(
        x_var="r",
        fixed_filters={"sigma": 0.2, "N": 10000},
        title_suffix="vary r"
    )

    # =========================
    # 3. Path count variation
    # =========================
    plot_case(
        x_var="N",
        fixed_filters={"sigma": 0.2, "r": 0.06},
        title_suffix="vary N"
    )



# =========================
# Load merged data
# =========================
def load_merged(alpha):
    lsm = pd.read_csv(f"lsm_results_alpha_{alpha}/lsm_summary.csv")
    bs  = pd.read_csv("eu_prices/bs_summary.csv")
    return pd.merge(lsm, bs, on=["S0","K","r","sigma","T","M","N"])




# =========================
# 2. Exercise boundary
# =========================
def plot_boundary(folder_path, args):

    files = [f for f in os.listdir(folder_path) if f.endswith(".pkl")]

    os.makedirs(f"plots/boundary_alpha_{args.alpha}_basis_{args.basis}", exist_ok=True)

    for f in files:
        pkl_path = os.path.join(folder_path, f)

        with open(pkl_path, "rb") as file:
            data = pickle.load(file)

        # skip call (no boundary)
        if data["option_type"] == "call":
            continue

        params = data["params"]
        exercise = data["exercise"]

        # map to corresponding CSV
        fname = f.replace("call_","").replace("put_","").replace(".pkl",".csv")
        df = pd.read_csv(f"paths/{fname}")

        path_cols = [c for c in df.columns if c not in
                     ["time_step","S0","K","r","sigma","T","M","N"]]
        S = df[path_cols].values

        M = S.shape[0] - 1
        boundary = []

        # ---- boundary computation (UNCHANGED LOGIC) ----
        for t in range(1, M):
            ex = exercise[t]
            if np.any(ex):
                boundary.append(np.max(S[t][ex]))
            else:
                boundary.append(np.nan)

        boundary = np.array(boundary)
        time = np.arange(1, M)

        plt.figure(figsize=(8,6))

        # boundary line
        plt.plot(time, boundary, marker="o", label="Boundary")

        # safe shading (avoid NaNs)
        mask = ~np.isnan(boundary)
        plt.fill_between(time[mask], np.min(boundary[mask])-1, boundary[mask],
                         alpha=0.2, label="Exercise Region")

        # labels
        plt.xlabel("Time Step (t)")
        plt.ylabel("Asset Price (S)")

        # title with params
        plt.title(f"K={params['K']}, r={params['r']}, sigma={params['sigma']}")

        plt.legend()
        plt.grid()

        save_path = f"plots/boundary_alpha_{args.alpha}_basis_{args.basis}/{f.replace('.pkl','.png')}"
        plt.savefig(save_path)
        plt.close()

        print(f"Saved: {save_path}")
# =========================
# 3. Scatter (single t)
# =========================
def plot_scatter(pkl_path, t=25):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    exercise = data["exercise"]

    fname = pkl_path.split("/")[-1].replace("call_","").replace("put_","").replace(".pkl",".csv")
    df = pd.read_csv(f"paths/{fname}")

    path_cols = [c for c in df.columns if c not in
                 ["time_step","S0","K","r","sigma","T","M","N"]]
    S = df[path_cols].values

    St = S[t]
    ex = exercise[t]

    plt.figure()
    plt.scatter(St[~ex], np.zeros_like(St[~ex]), alpha=0.5)
    plt.scatter(St[ex], np.ones_like(St[ex]), alpha=0.5)
    plt.title(f"Exercise scatter t={t}")

    os.makedirs("plots/scatter", exist_ok=True)
    plt.savefig(f"plots/scatter/scatter_t{t}.png")
    plt.close()


# =========================
# 4. Tau histogram
# =========================
def plot_tau(folder_path):
    files = [f for f in os.listdir(folder_path) if f.endswith(".pkl")]

    os.makedirs("plots/tau", exist_ok=True)

    for f in files:
        pkl_path = os.path.join(folder_path, f)

        with open(pkl_path, "rb") as file:
            data = pickle.load(file)

        tau = data["tau"]
        params = data["params"]

        plt.figure(figsize=(8,6))
        plt.hist(tau, bins=20)

        plt.xlabel("Exercise Time Step (tau)")
        plt.ylabel("Frequency")
        # plt.title(f"Exercise Time Distribution\n{f}")
        plt.title(f"K={params['K']}, r={params['r']}, sigma={params['sigma']}")
        plt.grid()

        save_path = f"plots/tau/{f.replace('.pkl','.png')}"
        plt.savefig(save_path)
        plt.close()

        print(f"Saved: {save_path}")


# =========================
# 5. Noise plot
# =========================
def plot_noise(alpha):
    df = load_merged(alpha)

    d = df[(df["sigma"]==0.2) & (df["r"]==0.06)].sort_values("N")

    for opt in ["call","put"]:
        plt.figure()
        plt.plot(d["N"], d[f"{opt}_price"], marker="o")
        plt.title(f"{opt} vs N")
        plt.grid()

        os.makedirs("plots/noise", exist_ok=True)
        plt.savefig(f"plots/noise/{opt}_noise.png")
        plt.close()


def plot_in_out_analysis():
    import os
    import pandas as pd
    import matplotlib.pyplot as plt

    file_path = "in_out_exp/in_out_comparison.csv"

    if not os.path.exists(file_path):
        print("File not found:", file_path)
        return

    df = pd.read_csv(file_path)
    df = df.sort_values("N_train")

    os.makedirs("plots/in_out", exist_ok=True)

    # Plot 1: In vs Out prices
    plt.figure(figsize=(8,6))
    plt.plot(df["N_train"], df["V0_in_sample"], marker="o", label="In-sample")
    plt.plot(df["N_train"], df["V0_out_sample"], marker="o", label="Out-of-sample")

    plt.xlabel("Number of Training Paths (N)")
    plt.ylabel("Option Price")
    plt.title("In-sample vs Out-of-sample Pricing")
    plt.legend()
    plt.grid()

    plt.savefig("plots/in_out/in_vs_out.png")
    plt.close()

    # Plot 2: Gap (Overfitting)
    gap = df["V0_in_sample"] - df["V0_out_sample"]

    plt.figure(figsize=(8,6))
    plt.plot(df["N_train"], gap, marker="o")

    plt.xlabel("Number of Training Paths (N)")
    plt.ylabel("In - Out Price Gap")
    plt.title("Overfitting Gap vs Number of Paths")
    plt.grid()

    plt.savefig("plots/in_out/gap.png")
    plt.close()

    print("Saved in_out analysis plots in plots/in_out/")


# =========================
# CLI
# =========================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--plot_paths", action="store_true",
                        help="Plot all path CSVs in paths/")
    parser.add_argument("--compare_eu_lsm", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--basis", type=int, default=2)
    parser.add_argument("--scatter", type=str)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--boundary", type=str, help="folder containing .pkl files")
    parser.add_argument("--tau", type=str, help="folder containing .pkl files")
    parser.add_argument("--in_out_analysis", action="store_true")

    args = parser.parse_args()

    if args.plot_paths:
        plot_all_paths()
    # if args.compare_eu_lsm:
    #     compare_eu_lsm(args.alpha)
    if args.compare_eu_lsm:
        compare_eu_lsm(args.alpha, args.basis)

    if args.boundary:
        plot_boundary(args.boundary, args)

    # if args.scatter:
    #     plot_scatter(args.scatter, args.basis)

    if args.tau:
        plot_tau(args.tau)

    # if args.noise:
    #     plot_noise(args.alpha)

    if args.in_out_analysis:
        plot_in_out_analysis()

if __name__ == "__main__":
    main()