# Lévy Process Diversification — Theorem-Level Verification

Numerical and analytical verification of the **harmful (adverse) diversification**
properties of one-dimensional and multivariate Lévy processes with no Gaussian
component.  The project reproduces results from the bounded-variation Lévy
framework covering Theorem 1–4, Propositions 2–13, and associated stable-law
examples (one-sided α-stable, Cauchy, compound Poisson, multivariate stable).

---

## Research Summary

Classical portfolio theory predicts that diversification reduces risk.  This
project demonstrates a systematic class of Lévy processes for which the opposite
holds: concentrating risk in a single position is stochastically preferable to
any convex combination of independent copies.  The conditions are:

| Condition | Role |
|-----------|------|
| **No Gaussian part** (A = 0) | Eliminates diffusion-driven diversification benefit |
| **Bounded variation** | Ensures integral ∫\|x\|≤1 \|x\| ν(dx) < ∞ |
| **No negative jumps** ν((−∞,0)) = 0 | Necessary for the one-sided dominance order |
| **h(x) = ν((x⁻¹,∞)) sub-additive** | Implies non-diversification |
| **h(x) concave (⟹ sub-additive)** | Implies reverse-diversification under majorization |

---

## Repository Structure

```
.
├── data/                    # Placeholder for synthetic model specs (no real market data)
├── src/                     # Core library modules
│   ├── levy_core.py         # LevyTriplet, h_transform, BV check, structural conditions
│   ├── stable_samplers.py   # CMS positive-stable, symmetric-stable, Cauchy samplers
│   ├── compound_poisson.py  # CompoundPoissonProcess simulation and exact zero-prob check
│   ├── dominance.py         # Empirical CDF, stochastic-dominance checker, violation metric
│   ├── majorization.py      # Simplex check, majorization order (ascending sort convention)
│   └── __init__.py
├── exp/                     # Experiment scripts — call src/ functions, write to results/
│   ├── exp_01_univariate_levy.py
│   ├── exp_02_compound_poisson.py
│   ├── exp_03_negative_jumps.py
│   ├── exp_04_cauchy.py
│   ├── exp_05_multivariate_levy.py
│   ├── exp_06_symmetric_multivariate.py
│   ├── exp_07_positive_stable.py
│   ├── exp_08_additional_stable.py
│   ├── exp_09_multivariate_cp.py
│   ├── exp_10_path_dependent_1.py
│   ├── exp_11_path_dependent_2.py
│   └── exp_12_time_horizon.py
├── tests/
│   ├── test_core_modules.py   # 18 unit tests for src/
│   └── test_experiments.py    # 10 integration/methodology tests
├── results/
│   ├── RESULTS.md             # Quantitative summary of all experiments
│   ├── exp_01_*.{csv,png}     # … per-experiment artefacts
│   └── …
├── AGENTS.md
├── README.md
└── .gitignore
```

---

## Quick Start

### 1 — Install dependencies

```bash
pip install numpy scipy pandas matplotlib seaborn statsmodels mpmath
```

All packages are available in the pre-configured environment.  No external data
download is required; every experiment uses synthetic model objects.

### 2 — Run the test suite

```bash
pytest tests/ -v
```

Expected output: **28 passed**.

### 3 — Run individual experiments

```bash
python exp/exp_01_univariate_levy.py   # ~ 30 s
python exp/exp_02_compound_poisson.py
python exp/exp_03_negative_jumps.py
python exp/exp_04_cauchy.py
python exp/exp_05_multivariate_levy.py
python exp/exp_06_symmetric_multivariate.py
python exp/exp_07_positive_stable.py
python exp/exp_08_additional_stable.py
python exp/exp_09_multivariate_cp.py
python exp/exp_10_path_dependent_1.py
python exp/exp_11_path_dependent_2.py
python exp/exp_12_time_horizon.py
```

Each script writes a CSV of diagnostics and one or more PNG plots into
`results/`.

---

## Experiments

### Exp 01 — Univariate positive-stable Lévy (Theorem 1, Props 2–3)

**Model**: One-sided α-stable, Lévy density c x^{−1−α} 1_{x>0}.  
**h(x)** = ν((x⁻¹,∞)) ∝ x^α — sub-additive **and** concave for α ∈ (0,1).  
**Checks**: sub-additivity residual R_sub(a,b) ≤ 0 ∀ a,b > 0; concavity
residual R_mid(a,b) ≥ 0 ∀ a,b > 0; negative-jump mass = 0.  
**Dominance sweep**: α ∈ {0.5, 0.8}, t ∈ {0.05…10}, θ ∈ Δ₂ dense grid,
majorization chain for n = 3.  
**Proposition 2**: truncated-mean sequences confirm infinite mean for α < 1.

### Exp 02 — Compound Poisson positive-jump models (Proposition 4)

**Models**: Pareto(α), Fréchet(α), InvGamma(α, 1) with α ∈ {0.5, 1, 1.5}.  
Transformed jump tail h_Y(x) = 1 − F_Y(x⁻¹).  
**Expected**: sub-additivity / concavity of h_Y for α ≤ 1 → non-diversification
and reverse-diversification; α > 1 → structural condition fails, order fails.

### Exp 03 — Negative-jump counterexamples (necessity)

**Models**: Mixed-sign compound Poisson — two-point {+a, −b}, bilateral Pareto,
symmetric stable.  
**Goal**: Show that P(Y < 0) > 0 breaks the non-diversification order for some
horizon and weight, confirming the no-negative-jumps condition is necessary.

### Exp 04 — Symmetric Cauchy rigidity (Theorem 2)

**Models**: Symmetric Cauchy (α = 1), non-Cauchy stable (α ∈ {0.7, 1.5}),
symmetric compound Poisson ±1.  
**Key result**: Convex combination of iid Cauchy(σ) equals Cauchy(σ) in
distribution ⟹ equality in CDF for all weights and horizons.  Non-Cauchy
symmetric stable laws fail this uniformity.

### Exp 05 — Multivariate projected Lévy measures (Proposition 5)

**Models**: 2-D and 3-D compound Poisson on positive orthant with iid Pareto
jump vectors.  
**Checks**: Projected tails T_θ ν((u,∞)) vs T_η ν((u,∞)) and alignment with
empirical CDF ordering of θᵀX_t vs ηᵀX_t.

### Exp 06 — Symmetric multivariate, projection invariance (Theorem 3)

**Models**: n = 3, symmetric Cauchy, symmetric CP ±e_i.  
**Checks**: Projection-invariance heatmap sup_u |R_proj(θ,η;u)| over Δ₃ pairs.
Theorem 3 predicts equality of projected laws iff projected measures coincide.

### Exp 07 — Positive α-stable, spectral measure criteria (Theorem 4, Example 3)

**Models**: n = 3, α = 0.5, spectral measures ρ_axis, ρ_diag, ρ_mix(λ),
ρ_unequal.  
**Checks**: Spectral α-moments m_i = ∫ ξ_i^α ρ(dξ); H(θ) = ∫(Σ θ_i ξ_i)^α ρ(dξ);
permutation invariance.  Discrete spectral sampler via CMS radial stable.

### Exp 08 — Additional stable-law tests (Props 6–7)

Symmetric 1-stable spectral support/balance conditions; independent heterogeneous
α_i-stable components with equal vs unequal stability indices; mixed-sign spectral
diagnostics A⁺(θ), A⁻(θ).

### Exp 09 — Multivariate compound Poisson: common vs independent counts (Props 8–9)

**Subcase A**: Common Poisson count N(t), jump vectors Y_j ∈ ℝ³.  Process-level
order mirrors jump-vector order.  
**Subcase B**: Independent componentwise CP with heterogeneous rates / jump laws.
Stronger reverse-diversification property generally fails.

### Exp 10 — Path-dependent functionals: maxima, ruin, storage (Prop 10, Cors 2–3)

Exact compound Poisson path simulation (exponential inter-arrival times).
Running maximum, finite-horizon ruin probability, and storage content all
inherit the adverse-diversification order from the terminal-value result.

### Exp 11 — Lévy-driven stochastic integrals, OU, integrated OU (Props 11–12, Cor 4)

Nonnegative deterministic kernel integrals Z_t = ∫₀ᵗ f(s,t) dX_s evaluated
exactly on pure-jump paths.  OU and integrated-OU transforms via exponential
kernels.  Integrated convex functionals W_t = ∫₀ᵗ g(X_s) ds.

### Exp 12 — Time-horizon non-uniformity (Proposition 13)

Compound Poisson with log PGF log Q(z), Q(z) = (2−√(1−z))/(2(1+√(1−z))).  
Taylor coefficients λ_k computed via `mpmath`; total intensity = log 4.  
Exact distribution via probability-generating-function / FFT convolution.  
**Short-horizon failure confirmed**: P(X_{0.1}=0) ≈ 0.8840 (theory 0.8840).

---

## Source Module Reference

### `src/levy_core.py`
- `LevyTriplet(A, nu_func, gamma0)` — stores triplet; `.bounded_variation_check(grid)`
- `h_transform(nu_func, x_grid)` — h(x) = ν((x⁻¹,∞)) by numerical integration
- `check_subadditivity(h_func, grid)` — R_sub = h(a+b)−h(a)−h(b), returns max
- `check_concavity(h_func, grid)` — midpoint concavity residual
- `check_negative_jump_mass(nu_func)` — ν((−∞,0))
- `majorization_check(theta, eta)` — ascending-sort partial-sum test
- `simplex_check(theta)` — θ ∈ Δₙ

### `src/stable_samplers.py`
- `sample_positive_stable(alpha, size, t, scale, seed)` — CMS algorithm for β=1
- `sample_symmetric_stable(alpha, size, t, scale, seed)` — symmetric (β=0)
- `sample_cauchy(size, scale, loc, seed)` — wraps `scipy.stats.cauchy`
- `validate_stable_scaling(alpha, n_sample)` — checks X_t =^d t^{1/α} X_1

### `src/compound_poisson.py`
- `CompoundPoissonProcess(lam, jump_dist)` — `.sample_terminal(t, n_paths, seed)`, `.zero_prob(t)`
- Helper functions for exact jump-path simulation used in Exps 10–11

### `src/dominance.py`
- `empirical_cdf(samples)` — sorted values and F values
- `stochastic_dominance(A, B, tau)` — returns `(dominates, violation, is_strict)`
- `violation_metric(A, B)` — max F_B − F_A on pooled grid

### `src/majorization.py`
- `is_majorized(theta, eta)` — True if θ ≺ η (ascending sort convention)
- `simplex_check(theta)` — alias exposed at package level
- `convex_weight_sweep(n, n_pts)` — dense grid over Δₙ edge for n=2

---

## Mathematical Conventions

| Symbol | Meaning |
|--------|---------|
| ν | Lévy measure (σ-finite on ℝ \ {0}) |
| h(x) = ν((x⁻¹,∞)) | Transformed positive tail, x > 0 |
| h_Y(x) = 1 − F_Y(x⁻¹) | Transformed jump tail for compound Poisson |
| Δₙ | Standard probability simplex in ℝⁿ |
| θ ≺ η (θ majorized by η) | Sorted partial sums: Σᵢ₌₁ᵐ θ₍ᵢ₎ ≥ Σᵢ₌₁ᵐ η₍ᵢ₎ ascending order |
| A ≤_st B | Stochastic dominance: F_A(x) ≥ F_B(x) ∀ x |
| violation | max_x (F_B(x) − F_A(x))₊ |

---

## Test Suite

```
tests/test_core_modules.py  — 18 unit tests
tests/test_experiments.py   — 10 methodology / integration tests
```

Key tests:
- `test_subadditivity_power_function` — h(x)=x^0.5 is sub-additive
- `test_h_superadditive_alpha_gt_1` — h(x)=x^1.5 violates sub-additivity
- `test_cauchy_weighted_sum` — weighted Cauchy sum equals single Cauchy
- `test_compound_poisson_zero_prob` — P(X_t=0)=exp(−λt) to 3 decimal places
- `test_proposition13_intensity` — sum λ_k ≈ log 4
- `test_reverse_diversification_stable` — α=0.5 reverse order holds under majorization

---

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for the full quantitative summary
with tables and references to generated plots.

---

## Dependencies

| Package | Version | Use |
|---------|---------|-----|
| numpy | ≥ 1.26 | Core arrays |
| scipy | ≥ 1.14 | Stable distributions, ECDFs, integration |
| pandas | ≥ 2.2 | Results tables |
| matplotlib | any | Plots |
| seaborn | any | Heatmaps |
| statsmodels | ≥ 0.14 | ECDF (alternative) |
| mpmath | any | High-precision coefficients (Exp 12) |

---

## License

MIT — for research and educational use only.  Not financial advice.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
