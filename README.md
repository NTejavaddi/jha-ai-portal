# JHA AI & Edge Intelligence Portal — Multi-Domain Systems Suite

[![Live Portal](https://shields.io)](https://github.io)
[![Colab Notebook](https://shields.io)](https://google.com)

### Tech Stack, Languages & Framework Icons
![Python](https://shields.io)
![Embedded C](https://shields.io)
![C++](https://shields.io)
![SQLite](https://shields.io)
![PyTorch](https://shields.io)
![SciPy](https://shields.io)
![NumPy](https://shields.io)
![Pandas](https://shields.io)
![Statsmodels](https://shields.io)
![JavaScript](https://shields.io)
![HTML5 Canvas](https://shields.io)
![Jupyter](https://shields.io)

---

## 1. Executive Summary & System Pipeline
This repository houses an interactive, zero-backend simulation and analytics suite solving **statistical, quantitative, and qualitative engineering & economic problems**. Each project integrates physical conservation laws, econometric modeling, and machine learning into browser-executable Colab/Jupyter-style notebooks with live Process Flow Diagrams (PFD).

```text
[Raw Data / Sensors] ──► [SQL / NumPy Wrangling] ──► [Physics & Econometric Models] ──► [ML / Optimization Engine] ──► [Interactive Canvas UI]
```

---

## 2. Detailed Breakdown of the 5 Projects

### Project 01: Green Hydrogen Sizer & Constrained Cost Optimizer (`hydrogen.html`)
* **Objective:** Minimizes the Levelized Cost of Hydrogen (LCOH) for a solar-powered PEM electrolyzer plant subject to equipment scaling bounds and real-gas compression thermodynamics.
* **Algorithms & Models:** Sequential Least Squares Programming (`SLSQP` constrained non-linear optimization), Peng-Robinson Equation of State (EOS) compressibility adjustment, and stoichiometric mass-balance reconciliation.
* **Governing Formulas:**
  * **Stoichiometric Mass Balance:** $\dot{m}_{H_2} = 0.021 \cdot P_{\text{solar, kW}}, \quad \dot{m}_{H_2O} = 9.01 \cdot \dot{m}_{H_2}$
  * **Real-Gas Fugacity Boundary:** $f = P \cdot Z \quad (Z = 1.054 \text{ at } 350\text{ Bar})$
  * **Lagrangian Cost Objective:** $\min_{x \in [0.5, 5.0]} \text{LCOH}(x) = \frac{C_{\text{fixed}} \cdot x + \sum_{t=1}^{24} (P_{\text{solar},t} \cdot T_{\text{tariff},t})}{\sum_{t=1}^{24} \dot{m}_{H_2,t} \cdot x}$
* **Input Data & Reference:**
  * **Primary Dataset:** Kaggle Renewable Hydrogen Production Dataset (`ziya07/renewable-hydrogen-production-dataset`) containing 24-hour solar irradiance (`Solar_kW`) and time-of-day industrial electricity tariffs (`Tariff` in INR/kWh), paired with a deterministic 24-hour synthetic fallback profile.

---

### Project 02: Carbon Basin Relational RDBMS & Regulatory Game Simulator (`carbon.html`)
* **Objective:** Links relational chemical reactor inventories with non-isothermal reaction kinetics and non-cooperative oligopoly carbon-trading strategies.
* **Algorithms & Models:** Normalized Relational Database (`SQLite3` DDL/DML/DQL with `PRIMARY KEY`, `FOREIGN KEY`, `CHECK`, and `ON DELETE CASCADE`), Arrhenius homogeneous rate law, and 2-player Strategic Normal-Form Game Theory (Nash Equilibrium solver).
* **Governing Formulas:**
  * **Arrhenius Rate Law:** $k(T) = k_0 \exp\left(-\frac{E_a}{R T}\right) \quad (k_0 = 0.5, \; E_a = 3800\text{ J/mol}, \; R = 8.314\text{ J/mol}\cdot\text{K})$
  * **Unreacted $\text{CO}_2$ Effluent:** $\dot{m}_{\text{CO}_2,\text{out}} = Q_{\text{feed}} \cdot \left(1 - 0.15 \cdot k(T)\right)$
  * **Nash Equilibrium Payoff Matrix:** $(s_1^*, s_2^*) = (\text{Upgrade}, \text{Upgrade}) \implies (-200, -200)$
* **Input Data & Reference:**
  * **Input Schema:** Relational tables `ChemicalFirms` (carbon cap allocations in tons) and `PlantReactors` (`CSTR`, `PFR`, `Batch` operating temperatures in Kelvin and throughput in GPM).

---

### Project 03: Petrochemical Econometric & Bernoulli Hydraulics Twin (`petrochemical.html`)
* **Objective:** Models macroeconomic monetary policy shocks on industrial feedstock demand and computes resulting frictional pressure drops across naphtha fractionation pipelines.
* **Algorithms & Models:** Ordinary Least Squares (`OLS`) with Gauss-Markov BLUE diagnostics, `SARIMAX(1,1,1)` multivariate time-series forecasting, and steady-state Bernoulli pipe flow hydraulics.
* **Governing Formulas:**
  * **Econometric Demand Specification:** $Q_{\text{GPM},t} = \beta_0 + \beta_1 (\text{WPI}_t) + \beta_2 (\text{Repo}_t) + \epsilon_t$
  * **Pipeline Velocity & Dynamic Pressure Drop:** $v = \frac{Q_{\text{m}^3/\text{s}}}{\pi (D/2)^2}, \quad \Delta P = \frac{1}{2} \rho_{\text{naphtha}} v^2 \quad (\rho = 780\text{ kg/m}^3, \; D = 0.10\text{ m})$
* **Input Data & Reference:**
  * **Input Series:** 36-month macroeconomic panel modeled on Reserve Bank of India (RBI) Policy Repo Rates (`5.5%–7.5%`), Wholesale Price Index (WPI) inflation (`1.8%–5.5%`), and naphtha distillation feed rates.

---

### Project 04: Fertilizer Slurry Mechanics & Solow-Swan Neural Twin (`fertilizer.html`)
* **Objective:** Evaluates hindered particulate settling velocities in dense fertilizer slurries alongside a deep neural network trained to predict macroeconomic steady-state capital accumulation.
* **Algorithms & Models:** Stokes' Law terminal velocity, Richardson-Zaki empirical hindered settling correlation, and a 3-layer PyTorch Multi-Layer Perceptron (`Linear -> ReLU -> Linear -> ReLU -> Linear`) trained via `Adam` and `MSELoss`.
* **Governing Formulas:**
  * **Free & Hindered Settling Velocity:** $v_{\text{free}} = \frac{g d_p^2 (\rho_p - \rho_f)}{18 \mu}, \quad v_{\text{hindered}} = v_{\text{free}} \cdot \varepsilon^{4.65}$
  * **Solow-Swan Steady-State Capital ($k^*$):** $k^* = \frac{s}{\delta + g}$ (learned from synthetic feature vectors $[s, \delta, g]$)
* **Input Data & Reference:**
  * **Input Parameters:** Particle diameter $d_p = 55\;\mu\text{m}$, solid density $\rho_p = 2300\text{ kg/m}^3$, slurry voidage $\varepsilon \in [0.50, 0.95]$, and 150-sample macroeconomic training tensors ($s, \delta, g \in [0.05, 0.35]$).

---

### Project 05: Computer Vision Thermal Safety Twin & CAPM Hedging Desk (`safety.html`)
* **Objective:** Detects hazardous thermal anomalies in distillation columns via pixel-matrix variance analysis and triggers automated physical purge valves alongside financial risk hedging.
* **Algorithms & Models:** Matrix trace and spatial variance feature extraction, Bounded Rationality threshold policy, Capital Asset Pricing Model (`CAPM`), and a PyTorch Policy Network (`Linear -> ReLU -> Softmax`).
* **Governing Formulas:**
  * **Thermal Matrix Variance & Trace:** $\sigma^2 = \frac{1}{N}\sum_{i,j} (I_{ij} - \mu)^2, \quad \text{Tr}(I) = \sum_i I_{ii}$
  * **CAPM Expected Hedging Return:** $E(R_i) = R_f + \beta_i (R_m - R_f) \quad (R_f = 6.5\%, \; R_m = 12.5\%)$
* **Input Data & Reference:**
  * **Input Matrices:** $10 \times 10$ simulated infrared thermal camera grids comparing nominal operating baselines ($15^\circ\text{C}–30^\circ\text{C}$, $\sigma^2 \approx 18.75$) against thermal runaway spikes ($15^\circ\text{C}–140^\circ\text{C}$, $\sigma^2 > 1100$).

---

## 3. Complete Libraries, Modules & Tools Inventory

| Category | Tools, Libraries & Modules | Role in Architecture |
| :--- | :--- | :--- |
| **Core Languages** | `Python 3.10+`, `SQL`, `JavaScript (ES6)`, `HTML5`, `CSS3` | Backend scientific modeling, relational queries, and zero-server interactive UI |
| **Data Engineering** | `pandas`, `numpy`, `sqlite3`, `glob`, `os` | Array vectorization, CSV ingestion, forward-fill cleaning, and in-memory RDBMS |
| **Optimization & Stats** | `scipy.optimize.minimize`, `statsmodels.api`, `SARIMAX` | Constrained Lagrangian optimization, OLS diagnostics, and time-series forecasting |
| **Deep Learning / AI** | `torch`, `torch.nn`, `torch.optim` | Feedforward neural networks (MLP), backpropagation, and softmax policy networks |
| **Visualization & UI** | `HTML5 Canvas API`, `matplotlib`, `seaborn` | Live Process Flow Diagrams (PFD), multi-series charts, and Colab/Jupyter themes |

---

## 4. Academic Textbooks & Literature Citations

### Chemical & Process Engineering References
1. **Thermodynamics & Equations of State:** Smith, J. M., Van Ness, H. C., Abbott, M. M., & Swihart, M. T. (2018). *Introduction to Chemical Engineering Thermodynamics* (8th ed.). McGraw-Hill Education. (Peng-Robinson EOS & Fugacity).
2. **Chemical Reaction Engineering:** Fogler, H. S. (2016). *Elements of Chemical Reaction Engineering* (5th ed.). Prentice Hall. (Arrhenius Kinetics & CSTR/PFR Balances).
3. **Fluid Mechanics & Particulate Operations:** McCabe, W. L., Smith, J. C., & Harriott, P. (2005). *Unit Operations of Chemical Engineering* (7th ed.). McGraw-Hill. (Bernoulli Equation, Stokes' Law & Richardson-Zaki Hindered Settling).

