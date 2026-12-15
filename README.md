# Entropy-Weighted Supply–Demand Mismatch and Ranking Stability under Bounded Perturbations
## 1. Study data and indicator system

The baseline evaluation uses the arithmetic means of the three annual case-input records for each city. Five composite indicators are calculated from two component scores with equal weights (0.5 and 0.5); the remaining four indicators use the supplied direct-input values. The baseline decision matrix contains three cities and nine benefit indicators.

| Code | Indicator | Criterion | Input type |
|---|---|---|---|
| J1 | Programme structure | Vocational education supply | Composite |
| J2 | Teacher quality | Vocational education supply | Composite |
| J3 | Number of schools | Vocational education supply | Direct |
| J4 | Student enrolment | Vocational education supply | Direct |
| J5 | Training conditions | Vocational education supply | Composite |
| J6 | Industrial structure | Industrial demand | Composite |
| J7 | Employment absorption | Industrial demand | Direct |
| J8 | Skill demand level | Industrial demand | Composite |
| J9 | Industrial transfer scale | Industrial demand | Direct |

`Data/Case/` contains the constructed inputs for the nine-indicator evaluation. `Data/Statistics/` contains separate city-level education and economic statistics used in the indicator-definition sensitivity scenarios. The statistical series do not replace the baseline case inputs in the principal evaluation.

## 2. Model construction

### 2.1 Entropy weighting and TOPSIS

Let $x_{ij}$ be the three-year mean of indicator $j$ for city $i$, with $m=3$ cities and $n=9$ indicators. Indicator proportions, entropy, divergence and global weights are calculated from the nonnegative raw decision matrix:

$$
p_{ij}=\frac{x_{ij}}{\sum_{i=1}^{m}x_{ij}},\qquad
E_j=-\frac{1}{\ln m}\sum_{i=1}^{m}p_{ij}\ln p_{ij},\qquad
d_j=1-E_j,\qquad
w_j=\frac{d_j}{\sum_{l=1}^{n}d_l}.
$$

The convention $0\ln 0=0$ is used. Min–max normalization is applied separately for the distance calculation:

$$
r_{ij}=\frac{x_{ij}-\min_i x_{ij}}{\max_i x_{ij}-\min_i x_{ij}}.
$$

For the Technique for Order Preference by Similarity to Ideal Solution (TOPSIS), the weighted matrix is $v_{ij}=w_jr_{ij}$. Positive and negative ideal solutions are the column maxima and minima of the weighted matrix. With Euclidean distances $D_i^+$ and $D_i^-$ to the two ideals, the closeness coefficient is

$$
C_i=\frac{D_i^-}{D_i^++D_i^-}.
$$

The criterion-level weight is the sum of the corresponding global indicator weights. Within-criterion weights are obtained by dividing each indicator weight by that sum. This decomposition preserves the original entropy weights rather than introducing a separate weighting procedure. Intermediate calculations retain floating-point precision.

### 2.2 Supply–demand mismatch

The supply and demand indices use the within-criterion weights for J1–J5 and J6–J9, respectively:

$$
S_i=\frac{\sum_{j=1}^{5}w_jr_{ij}}{\sum_{j=1}^{5}w_j},\qquad
D_i=\frac{\sum_{j=6}^{9}w_jr_{ij}}{\sum_{j=6}^{9}w_j},\qquad
\Delta_i=S_i-D_i.
$$

The asymmetric mismatch penalty and mismatch-adjusted matching index are

$$
M_i=\gamma_-\max(0,-\Delta_i)^p+\gamma_+\max(0,\Delta_i)^p,
\qquad A_i=C_i\exp(-\lambda M_i).
$$

The directional deviation measures relative index-based mismatch. The matching index retains overall TOPSIS performance while discounting it according to the mismatch penalty.

### 2.3 Ranking stability under bounded perturbations

Each weight is multiplied by $1+\delta_j$, where $\delta_j\in[-\alpha,\alpha]$ and $0\leq\alpha<1$. A common perturbation vector is applied to all cities. Positive rescaling of all weights does not change TOPSIS closeness. With $q_j=(1+\delta_j)^2$, $a_{ij}=w_j^2(1-r_{ij})^2$ and $b_{ij}=w_j^2r_{ij}^2$, the distance ratio is

$$
R_i(\boldsymbol q)=\frac{\sum_j b_{ij}q_j}{\sum_j a_{ij}q_j},\qquad
C_i(\boldsymbol q)=\frac{\sqrt{R_i(\boldsymbol q)}}{1+\sqrt{R_i(\boldsymbol q)}}.
$$

Individual closeness bounds are calculated by cyclic coordinate search and independently checked by enumerating all $2^9=512$ endpoint combinations. For a pair with a strict baseline order, the lower bound of the higher-ranked city must exceed the upper bound of the lower-ranked city to guarantee strict ranking preservation. The first intersection of these individual bounds defines the conservative guarantee radius. Shared-weight endpoint tie thresholds are calculated separately by solving the equality condition along each endpoint direction; they provide upper bounds on the continuous shared-weight tie radius, not exact global reversal radii.

Monte Carlo experiments use independent uniform perturbations across indicator dimensions and a shared perturbation vector across cities within each trial. The generator is reset to the specified seed for each perturbation radius. The 2.5th and 97.5th percentiles describe the central 95% of the simulated closeness values.

## 3. Parameter settings

The executable configuration is stored in `Code/config.json`.

| Parameter | Setting |
|---|---|
| Cities | Kunming, Yuxi, Qujing |
| Observation years | 2022, 2023, 2024 |
| Number of supply / demand indicators | 5 / 4 |
| Composite-indicator component weights | 0.5, 0.5 |
| Baseline entropy input | Nonnegative three-year mean matrix |
| Baseline distance normalization | Min–max |
| Distance metric | Euclidean |
| Shortage penalty coefficient ($\gamma_-$) | 2 |
| Surplus penalty coefficient ($\gamma_+$) | 1 |
| Penalty exponent ($p$) | 2 |
| Exponential discount parameter ($\lambda$) | 1 |
| Perturbation radii ($\alpha$) | 0.10, 0.20 |
| Endpoint combinations per radius | 512 |
| Monte Carlo trials per radius | 100,000 |
| Random number generator | NumPy PCG64 |
| Random seed | 202611 |
| Monte Carlo percentile interval | 2.5%, 97.5% |
| Interquartile-range screening multiplier | 1.5 |
| Standard-deviation screening threshold | 3 |
| VIKOR group utility coefficient | 0.5 |
| Grey relational distinguishing coefficient | 0.5 |
| Numerical arithmetic | CPU, float64 |

### 3.1 Mismatch parameter sensitivity

The indicator matrix, entropy weights and baseline closeness coefficients remain fixed during mismatch parameter sensitivity analysis.

| Parameter | Baseline | Grid values |
|---|---:|---|
| $\gamma_-$ | 2 | 1.5, 2, 3 |
| $\gamma_+$ | 1 | 0.5, 1, 1.5 |
| $p$ | 2 | 1.5, 2, 3 |
| $\lambda$ | 1 | 0.5, 1, 1.5 |

The full factorial grid contains $3^4=81$ combinations. The one-factor analysis changes one parameter at a time from the baseline. The selected joint setting is $(\gamma_-,\gamma_+,p,\lambda)=(3,0.5,3,0.5)$.

### 3.2 Methodological comparisons

Protocol (a) fixes the entropy weights calculated from raw indicator means and compares min–max, vector and mean normalization. Protocol (b) recalculates entropy weights from the min–max normalized matrix. Each normalization protocol uses its own weighted column extrema as ideal solutions.

The comparison routines also implement the Analytic Hierarchy Process (AHP) combined with TOPSIS, VIKOR (VlseKriterijumska Optimizacija I Kompromisno Resenje), and grey relational analysis. The configured AHP comparison uses the importance vector `(3, 3, 2, 2, 1, 3, 1, 1, 1)` in J1–J9 order, a reciprocal ratio matrix and a random consistency index of 1.45. The VIKOR routine uses baseline entropy weights and a group utility coefficient of 0.5. Grey relational analysis uses the min–max matrix, baseline entropy weights, a positive ideal reference and a distinguishing coefficient of 0.5. Spearman rank correlation is calculated against the baseline ranking.

## 4. Repository files

Extract `Data.zip` and `Code.zip` into the same repository root, retaining their directory structure.

| File | Description |
|---|---|
| `Data/Case/components.csv` | Contains the two component scores for each of the five composite indicators across the nine city-year combinations. |
| `Data/Case/direct.csv` | Contains the four direct-input indicators for each city and year. |
| `Data/Statistics/economy.csv` | Contains city-year economic output, enterprise-size and employment statistics for indicator-definition scenarios. |
| `Data/Statistics/education.csv` | Contains city-year school counts and student enrolment statistics for education scenarios. |
| `Code/config.json` | Defines the indicator order, study scope, model parameters, sensitivity grids and input/output paths. |
| `Code/hardware.json` | Records the supplied reference hardware and software environment specifications. |
| `Code/requirements.txt` | Lists the pinned Python dependencies for the main calculation and reporting workflow. |
| `Code/optional.txt` | Lists additional dependencies for Word and spreadsheet import and cross-checking routines. |
| `Code/inputs.py` | Reads and validates the input records, aggregates composite indicators and performs separate data-quality checks. |
| `Code/model.py` | Implements entropy weighting, TOPSIS, mismatch adjustment, dimension profiles, method comparisons and parameter sensitivity analysis. |
| `Code/solver.py` | Calculates individual bounds, conservative guarantee radii, shared-weight endpoint thresholds and Monte Carlo ranking statistics. |
| `Code/scenarios.py` | Evaluates annual, leave-one-year-out and alternative indicator-definition scenarios using the supplied input series. |
| `Code/reproduce.py` | Runs the complete evaluation workflow and exports numerical outputs, tables, figures and execution metadata. |
| `Code/verify.py` | Independently checks exported calculations, parameter-grid coverage and recorded input and output hashes. |
| `Code/figures.py` | Generates the research framework, indicator weights, dimension profiles and perturbation interval graphics. |
| `Code/booklet.py` | Compiles the generated tables and figures into the PDF study report. |
| `Code/prepare.py` | Imports the annual direct and composite case-input tables from a compatible Word appendix. |
| `Code/yearbooks.py` | Extracts selected economic and employment fields from the 2023–2025 Yunnan Statistical Yearbook archives. |
| `Code/check_article.py` | Compares exported manuscript tables and figure data with a supplied Word manuscript and Excel workbook. |
| `Code/check_appendix.py` | Compares generated calculation records with tables in a supplied Word appendix. |
| `README.md` | Describes the study configuration, model implementation, repository files and execution workflow. |

## 5. Installation and execution

Run the following commands from the repository root in a Python environment compatible with `Code/requirements.txt`:

```bash
python -m pip install -r Code/requirements.txt
python Code/reproduce.py
python Code/verify.py
```

For numerical outputs without figures or the PDF report:

```bash
python Code/reproduce.py --no-plots
python Code/verify.py
```

The default input and output directories are `Data/` and `Run/`. Custom paths and a separate configuration file may be specified as follows:

```bash
python Code/reproduce.py --data Data --output Run --config Code/config.json
python Code/verify.py --data Data --output Run
```

The optional document and spreadsheet utilities require the additional packages in `Code/optional.txt`:

```bash
python -m pip install -r Code/optional.txt
```

The main reproduction workflow reads the four supplied CSV files directly; it does not require the optional document import utilities or original yearbook archives.

## 6. Generated outputs

The main workflow writes its outputs to `Run/`.

| Path | Contents |
|---|---|
| `Run/outputs/A0_*.csv` | Annual case-input matrices and component aggregation records. |
| `Run/outputs/A1_*.csv` | Three-year means, entropy values, divergence coefficients and indicator weights. |
| `Run/outputs/A2_minmax.csv` | Min–max normalized baseline matrix. |
| `Run/outputs/A3_weighted.csv` | Weighted matrix and positive and negative ideal solutions. |
| `Run/outputs/A4_*.csv` | Ideal distances, closeness coefficients, supply–demand indices and mismatch-adjusted matching indices. |
| `Run/outputs/A5_*.csv` | Statistical indicator definitions and temporal and indicator-definition scenario outputs. |
| `Run/outputs/A6_*.csv` | Dimension profiles, data-entry test records and outlier screening results. |
| `Run/outputs/A7_*.csv` | Coordinate-search bounds, endpoint enumerations, directional roots and stability radii. |
| `Run/outputs/A8_*.csv` | Monte Carlo perturbation records, ranking frequencies and closeness percentiles. |
| `Run/outputs/A9_*.csv` | AHP judgment matrix, consistency calculations and VIKOR intermediate results. |
| `Run/outputs/A10_grey.csv` | Grey relational coefficient matrix and relational grades. |
| `Run/outputs/A11_*.csv` | Alternative normalization matrices, recalculated entropy weights and ideal distances. |
| `Run/outputs/A12_*.csv` | Complete 81-combination mismatch parameter grid and ranking summary. |
| `Run/outputs/A13_methods.csv` | Comparative evaluation outputs and rank correlations. |
| `Run/tables/` | Five manuscript tables and numerical plotting data for Figures 2 and 3. |
| `Run/figures/` | PNG and PDF graphics generated from the calculation outputs. |
| `Run/Study.pdf` | Compiled study report generated by the default plotting workflow. |
| `Run/logs/experiment.log` | Execution log for the reproduction workflow. |
| `Run/logs/run.json` | Run configuration, software environment, command, timing and file hashes. |
| `Run/logs/validation.csv` | Numerical and file-integrity checks produced by `verify.py`. |
