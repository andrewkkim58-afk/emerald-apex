# THE EMERALD APEX: Unified Spectral Dominance

[![DOI: 10.5281/zenodo.25601398](https://zenodo.org/badge/DOI/10.5281/zenodo.25601398.svg)](https://doi.org/10.5281/zenodo.25601398)
[![DOI: 10.5281/zenodo.19252002](https://zenodo.org/badge/DOI/10.5281/zenodo.19252002.svg)](https://doi.org/10.5281/zenodo.19252002)
[![DOI: 10.5281/zenodo.19205731](https://zenodo.org/badge/DOI/10.5281/zenodo.19205731.svg)](https://doi.org/10.5281/zenodo.19205731)
[![Website](https://img.shields.io/badge/Live_Vault-Active-emerald)](https://emerald-systems.ai)

**Emerald Research Group** | Lead Researcher: Andrew Kim

This repository contains the foundational code, theoretical manuscripts, and analytical telemetry for the **Emerald Apex** framework—a closed operator-theoretic synthesis for achieving deterministic stability in noisy dynamical systems.

---

## Unitary Counter-Rotating Spinor Phase Twist (Quickstart)

A strictly unitary, Hermitian-safe counter-rotating spinor phase twist:

$$\hat{\mathbf{u}}_\pm \to e^{\pm i\theta(t, k_z)} \hat{\mathbf{u}}_\pm$$

breaks coherent triad mode-locking at the critical threshold $\epsilon_{\mathrm{spin}}^* \approx 0.008\text{–}0.015$ with zero direct energy-dissipation tax.

### 60-Second Local Sanity Check
Reproduce the baseline (`eps_spin = 0.0`) vs. twisted enstrophy suppression knee and work extraction delta at $N=64^3$ (or pass `--n 128` for the full knee sweep):

```bash
git clone https://github.com/andrewkkim58-afk/emerald-apex.git
cd emerald-apex
python3 -m venv .venv && source .venv/bin/activate
pip install jax jaxlib numpy
python repro_spinor_twist.py --n 64
```

### Key Numerical Results (JAX / Bare-Metal GPU)
* **3D Navier–Stokes ($N = 512^3$, $134\text{M}$ cells):** $-82.1\%$ residual enstrophy collapse, $+4.80\%$ pulsed low-$k$ work extraction gain.
* **3D Elsässer MHD:** $-46.6\%$ suppression knee.
* **2D Focusing NLS:** $-6.0\%$ peak filamentation.
* **3D SU(2) Yang–Mills:** $-62.2\%$ cascade suppression ($\|D_i E_i\|_2 = 7.03 \times 10^{-5}$).

**Archive & Data (22 JAX scripts):** [Zenodo DOI: 10.5281/zenodo.25601398](https://doi.org/10.5281/zenodo.25601398)  
**Terminal Vault:** [emerald-systems.ai](https://emerald-systems.ai)

---

## 📚 Formal Publications

The framework is bifurcated into two foundational layers:

- **Layer 1 (The Microscopic):** *Spectral Phase-Less Transition Travel: Operator-Theoretic and Gauge-Geometric Foundations*
  - **DOI:** [10.5281/zenodo.19252002](https://doi.org/10.5281/zenodo.19252002)
- **Layer 2 (The Macroscopic):**
  - *The Emerald Apex: Solipsistic Phase Transitions and the Kim-Einstein Field Law*
  - **DOI:** [10.5281/zenodo.19205731](https://doi.org/10.5281/zenodo.19205731)

## ⚙️ Core Artifacts

1. **`kalki_telemetry.py` (JAX Simulation Engine)**  
   The bare-metal execution script. It computes high-dimensional matrix exponentials to empirically validate spectral lifting, semigroup suppression, and von Neumann entropy collapse ($S \to 0$).
2. **`index.html`**  
   The terminal interface for the Vault, rendering canonical equations and the "Kalki" spectral regime.

## 🚀 Reproduction Protocol
Requires JAX (64-bit precision).
```bash
pip install jax jaxlib numpy
python kalki_telemetry.py
```

## 🟢 Phase 4: The WXY-8 Manifold Hypervisor (Manuscript V)

**Axiomatic Bounding of Thermodynamic Drift in Heterogeneous LLM Training**

Phase 4 elevates Emerald Apex from a hardware offloading experiment into a formalized operator-theoretic framework. We treat the 192GB DDR5 system memory as a **pristine anchor manifold** and the RTX 5090 VRAM as an **active computational arena**. 

During optimization, momentum-based solvers (AdamW) cause the network to fracture away from its out-of-core anchor—a phenomenon defined as **Thermodynamic Drift ($\epsilon_t$)**. The WXY-8 Hypervisor computes the orthogonal leakage of the active weights across the PCIe bus and applies a dynamic propensity penalty ($\mu$) to enforce a strict spectral gap.

### Key Breakthroughs
- **The Spectral-Empirical Trade-off:** Empirical proof on a 1.5B parameter causal transformer demonstrating that gradient-level projection minimizes loss but suffers linear momentum leakage, whereas absolute weight-level projection achieves a strict plateau ($\epsilon_t \approx 0.66$).
- **The Manifold Lock:** Bypassing the optimizer to physically squash weights back into the permitted geometry post-update, trapping the LLM in a mathematical cage without catastrophic learning failure.
- **Multi-Anchor Topological Retention:** Theoretical proofs for extending the operator to support multi-anchor subspaces, laying the mathematical groundwork for continuous learning without catastrophic interference.

### 🚀 Reproducing the Bare-Metal Telemetry
```bash
# 1. Setup sterile Equinox/JAX environment
conda create -n emerald_env python=3.11 -y
conda activate emerald_env
pip install -U "jax[cuda12]" equinox optax numpy
conda install -c conda-forge matplotlib -y

# 2. Fire the reactor 
python run_regime_a.py         # Regime A: Gradient Projection (Soft Bounding)
python emerald_apex_phase4.py  # Regime B: Absolute Weight Projection (Hard Lock)
python plot_telemetry.py       # Render dual-axis telemetry graphs
```