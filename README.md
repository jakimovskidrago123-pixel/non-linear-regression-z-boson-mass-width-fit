## Z⁰ Boson Mass and Width Extraction (Chi-Squared Loss Optimisation)

This project performs a physics-informed parameter estimation pipeline to extract the **mass** and **width** of the Z⁰ boson using 2 detector datasets.  
The cross section model is the differentiable Breit–Wigner resonance:

σ(E) = [12πE² Γ_ee²] / [m_Z² ((E² − m_Z²)² + (m_Z Γ_Z)²)]

We convert units (nb → GeV⁻²), perform data cleaning, combine detectors, filter outliers, and then minimise the χ² loss to learn the optimal model parameters (m_Z, Γ_Z) that best explain the measurements.

### Features
- χ² loss minimisation with SciPy’s `fmin` 
- robust outlier rejection (iterative Nσ → 3σ)
- learned model parameters: Z⁰ mass + width + lifetime
- uncertainty quantification via χ² contour envelope
- 2D + 3D visualisation of the loss surface L(m_Z, Γ_Z)

### Results
The pipeline returns:
- **learned** m_Z  (GeV)
- **learned** Γ_Z  (GeV)
- derived τ_Z  (s)
- uncertainty intervals from χ²min + 1 level set

### Tech Stack
Python, NumPy, SciPy, Matplotlib

---

### Files
- `non-linear regression z bozon.py` — main analysis code
- `z_boson_data_1.csv`
- `z_boson_data_2.csv`
