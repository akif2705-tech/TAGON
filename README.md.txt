TAGON: Topology-Aware Graph-Based Optimization Network

This repository contains the official implementation of TAGON, a novel framework for multi-objective optimization that integrates Persistent Homology (PH), Graph Neural Networks (GNNs), and Gaussian Process Regression (GPR).
TAGON is designed to efficiently explore continuous decision spaces, identify knee regions on Pareto fronts, and achieve high-quality solutions with minimal evaluations.

🔑 Key Features

Persistent Homology (PH): Extracts topological features such as long-lived loops to identify knee points on Pareto fronts.

Motif-Aware GNN: Learns higher-order structures (edges and triangle motifs) for structural representation of solutions.

Uncertainty-Aware Acquisition: Balances exploitation of knee regions with exploration via GPR predictive variance.

Global + Local Search: Combines random candidate exploration (LHS/Sobol/Thompson sampling) with CMA-ES refinement.

Evaluation Metrics: Supports Hypervolume (HV) and Inverted Generational Distance (IGD+) for benchmark analysis.

Case Studies: Includes synthetic benchmarks (KNO2, ZDT6) and an engineering case (Vo-CAP die optimization).

📂 Repository Structure
TAGON/
│
├── tagon/                     # Core library
│   ├── ph_utils.py            # Persistent homology utilities
│   ├── gnn.py                 # Graph Neural Network (motif-aware)
│   ├── gpr.py                 # Gaussian Process regression
│   ├── acquisition.py         # TAGON acquisition function
│   ├── optimizer.py           # Global + CMA-ES optimizer
│   ├── metrics.py             # HV and IGD+ metrics
│   └── utils.py               # Helper functions
│
├── benchmarks/                # Benchmark problems
│   ├── kno2.py
│   └── zdt6.py
│
├── case_study/                # Real-world application
│   └── vocap.py               # Vortex ECAP die optimization (placeholder)
│
├── run_tagon.py               # Example runner script
├── requirements.txt           # Dependencies
└── README.md                  # This file

Installation
git clone https://github.com/<your-username>/TAGON.git
cd TAGON
pip install -r requirements.txt

Usage

Run TAGON on a benchmark (e.g., KNO2):

python run_tagon.py --benchmark kno2 --budget 30


Run TAGON on the Vo-CAP engineering case study:

python run_tagon.py --case vocap --budget 69

Results

On KNO2, TAGON achieved superior knee awareness and higher Pareto coverage compared to ParEGO and TSEMO.

On Vo-CAP, TAGON outperformed NSGA-II and Taguchi-GRA with only 69 FEM simulations, achieving:

+11% higher effective strain

–4% lower press load

Normalized HV = 1.07

Citation

If you use TAGON in your research, please cite:

Yerlikaya, M.A., Beytüt, H., Yiğid, O., Karabey, Ö., Özbeyaz, K.
"A Novel Framework for Multi-Objective Optimization Integrating Persistent Homology and Graph-Based Learning: TAGON"

📌 License

MIT License – see LICENSE file for details.