# Bermudan Option Pricing using LSM

This project implements Bermudan option pricing using the Longstaff-Schwartz Method (LSM), along with extensive experiments on:

- European vs Bermudan pricing
- Optimal exercise policy
- Noise in policy estimation
- In-sample vs Out-of-sample generalization

---

## 🚀 What are we doing?

We model asset prices using GBM and learn an optimal stopping policy using LSM.  
The policy is then analyzed across different settings to understand:

- When early exercise is optimal
- How model complexity and data size affect policy
- How well the learned policy generalizes

---

<!-- ## 📁 Project Structure

paths/                  # Simulated GBM paths  
lsm_results*/           # LSM outputs (prices + policies)  
eu_prices/              # European BS prices  
plots/                  # All generated plots  
in_out_exp/             # In vs Out of sample results  

generate_paths.py       # Path simulation  
run_lsm.py              # Bermudan pricing (LSM)  
run_eu.py               # European pricing (BS)  
utils.py                # Plotting + analysis  
run_in_out_sample.py    # In vs Out experiment   -->

---

## ⚙️ Step-by-Step Experiments

### 1️⃣ Generate Paths

```bash
bash generate_all_paths.sh
```

---

### 2️⃣ Run LSM (Bermudan Pricing)

```bash
python run_lsm.py --alpha 0.0
```

---

### 3️⃣ Run European Pricing (Black-Scholes)

```bash
python run_eu.py
```

---

### 4️⃣ Price Comparison Plots

```bash
python utils.py --compare_eu_lsm --alpha 0.0
```

---

### 5️⃣ Exercise Policy Analysis

```bash
python utils.py --boundary lsm_results_alpha_0.0/detailed
python utils.py --tau lsm_results_alpha_0.0/detailed
```

---

### 6️⃣ Noise Analysis

```bash
python utils.py --noise --alpha 0.0
python run_lsm.py --alpha 10.0
```

---

### 7️⃣ In-Sample vs Out-of-Sample

```bash
python run_in_out_sample.py
python utils.py --in_out_analysis
```

---

## 📊 Key Insights

- Call options: no early exercise (no boundary)
- Put options: clear exercise boundary exists
- Higher σ → less early exercise
- Larger N → smoother and more stable policy
- Small N → overfitting (in-sample > out-of-sample)
- Large N → good generalization

---

## 🧠 Core Idea

LSM is not just pricing — it learns a stopping policy.

---

## ✅ Requirements

- Python 3.x
- numpy
- pandas
- matplotlib
- scikit-learn
