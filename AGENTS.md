# AGENTS.md — Architectural & Engineering Governance Specification

This document is the binding Single Source of Truth (SSOT) for all human contributors and automated coding agents developing the undergraduate AI course project: **AI GridWorld using MDP and Model-Based RL** (`gridworld-mdp-rl`).

Every architectural boundary, mathematical definition, runtime constraint, and verification gate specified below is strictly enforceable. No implementation step may violate or weaken these rules.

---

## 1. Runtime Environment & Toolchain (Windows 11 Home Native)

### 1.1 Operating System & Shell Discipline
- **Target OS**: Windows 11 Home Native using **PowerShell** (`powershell.exe` / Windows PowerShell 5.1+).
- **Forbidden Shell Idioms**: NEVER use or recommend Unix-only shell commands or POSIX syntax (`rm -rf`, `export VAR=...`, `grep`, `head`, `tail`, `chmod`, `ln -s`, `cat << 'EOF'`, or bash `&&` chaining incompatible with Windows PowerShell 5.1).
- **Mandatory Path Handling**:
  - In shell commands, use PowerShell-native cmdlets (`Get-ChildItem`, `Remove-Item`, `Select-String`, `Get-Content`) and semicolons (`;`) with exit-code checks.
  - In Python source code and tests, use `pathlib.Path` exclusively for all filesystem path construction, resolution, and traversal. Never hardcode OS-specific path separators (`\` or `/`) via string concatenation.

### 1.2 Python Version & `uv` Project Workflow
- **Python Version**: Strictly Python 3.13 (`requires-python = ">=3.13,<3.14"` in `pyproject.toml`, pinned via `.python-version` to `3.13`).
- **Package & Environment Manager**: `uv` (already installed on the host).
  - **Mandatory Workflow Commands**: Use native `uv` project commands ONLY:
    - `uv init`
    - `uv add <package>`
    - `uv add --dev <package>`
    - `uv sync`
    - `uv run <command>`
    - `uv export`
  - **Strictly Forbidden**: NEVER invoke `uv pip install`, raw `pip install`, `python -m pip`, `conda`, `poetry`, or `pipenv`.

### 1.3 Minimalist Dependency Whitelist
- **Core Runtime Dependencies** (allowed in `[project.dependencies]`):
  - `numpy` — vectorized state/action arrays, Bellman updates, transition tensors, and seeded RNG (`np.random.default_rng`).
  - `matplotlib` — headless 2D GridWorld heatmaps, policy vector plots, and convergence/sensitivity figures.
  - `pandas` — structured tabular formatting and CSV/Markdown exports.
  - `pyyaml` — loading and validating experiment YAML configuration files.
- **Development Dependencies** (allowed in `[dependency-groups.dev]`):
  - `pytest` — unit, mathematical trace, and integration testing.
  - `ruff` — static linting and code formatting.
- **Explicitly Banned Dependencies**: Do NOT add `gymnasium`, `scipy`, `seaborn`, `torch`, `tqdm`, `rich`, or any unapproved third-party library.

### 1.4 Mandatory UTF-8 File I/O Enforcement
- Windows locales (including Traditional Chinese Windows `cp950`) default to non-UTF-8 encodings if `encoding` is omitted.
- **Every** file read or write across the entire repository MUST explicitly pass `encoding="utf-8"`:
  - `Path.read_text(encoding="utf-8")` and `Path.write_text(..., encoding="utf-8")`
  - `open(..., encoding="utf-8")`
  - `yaml.safe_load(...)` fed from an `encoding="utf-8"` file stream
  - `DataFrame.to_csv(..., encoding="utf-8")`
  - `logging.FileHandler(..., encoding="utf-8")`
  - All Markdown, CSV, JSON, YAML, and SVG exports.

---

## 2. Strict English-Only Policy

- **100% Academic English**: Every file and generated artifact in this repository MUST be written strictly in clear, formal academic/engineering English:
  - Python source code, module/class/function/variable names, type annotations, docstrings, and inline comments
  - YAML configuration files and YAML comments
  - Console output, structured log messages, and error/exception messages
  - CLI `--help` descriptions, argument labels, and usage examples
  - CSV column headers, cell annotations, and Markdown tables
  - Matplotlib figure titles, axis labels, tick annotations, colorbars, and legends
  - Auto-generated `report.md` prose and captions
- **Zero CJK Characters**: Zero Chinese characters (or any non-ASCII CJK characters) are permitted anywhere in the repository or in any generated output file.

---

## 3. Layered Architecture (`src/` Layout) & Dependency Boundaries

### 3.1 Canonical Repository Structure
All production code MUST use a `src/` package layout rooted at `src/gridworld_mdp/`:

```text
gridworld-mdp-rl/
├── AGENTS.md
├── pyproject.toml
├── uv.lock
├── configs/
│   └── default.yaml
├── src/
│   └── gridworld_mdp/
│       ├── __init__.py
│       ├── config.py                  # Frozen dataclass config loader & YAML validator
│       ├── cli.py                     # Single CLI entry point (`uv run gridworld ...`)
│       ├── env/
│       │   ├── __init__.py
│       │   ├── grid_spec.py           # Coordinate & indexing SSOT (1-based (col, row), 0..11, (x, y))
│       │   ├── exact_model.py         # Mode A: Analytical MDP transition & reward model
│       │   ├── simulator.py           # Seeded stochastic step simulator
│       │   └── empirical_model.py     # Mode B: Model-Based RL sampler & TC -> TP estimator
│       ├── algorithms/
│       │   ├── __init__.py
│       │   ├── common.py              # TransitionModel Protocol, convergence checker, tie-breaker, result types
│       │   ├── value_iteration.py     # Version 1 (V1): State-Value Iteration solver on V_k(s)
│       │   └── q_value_iteration.py   # Version 2 (V2): Q-Value Iteration solver on Q_k(s, a)
│       ├── experiments/
│       │   ├── __init__.py
│       │   ├── runner.py              # End-to-end Mode A & Mode B experiment orchestrator
│       │   ├── gamma_analysis.py      # Discount factor (gamma) sensitivity experiments
│       │   └── monte_carlo_eval.py    # Empirical Monte Carlo policy rollout evaluator
│       ├── visualization/
│       │   ├── __init__.py
│       │   ├── grid_plotter.py        # 2D GridWorld value/Q-value heatmaps & policy arrow overlays
│       │   └── chart_plotter.py       # Convergence curves, gamma plots, Mode A vs. Mode B charts
│       └── reporting/
│           ├── __init__.py
│           ├── exporters.py           # CSV & Markdown exporters (including 12x12 TC and TP matrices)
│           ├── logger.py              # UTF-8 console & file logging setup
│           └── report_builder.py      # Automated academic report.md builder
├── tests/
│   └── ...
└── outputs/                           # Generated runtime artifacts (gitignored except if tracked)
    ├── figures/
    │   ├── svg/
    │   └── png/
    ├── tables/
    ├── logs/
    └── report.md
```

### 3.2 Strict Unidirectional Dependency Rule
Module imports MUST strictly respect the following directed acyclic dependency graph:

```text
config -> env -> algorithms -> experiments -> (visualization, reporting) -> cli
```

- **Upward Imports Forbidden**: Lower layers MUST NEVER import from higher layers (e.g., `env` must never import `algorithms`; `algorithms` must never import `experiments`, `visualization`, or `reporting`).
- **Pure Consumers (`visualization` & `reporting`)**:
  - `visualization/` and `reporting/` are strictly read-only presentation and serialization layers.
  - They MUST NEVER execute Bellman backups, compute transition probabilities, perform policy extraction math, or mutate solver result objects.
- **Single CLI Entry Point**:
  - `src/gridworld_mdp/cli.py` is the sole user-facing execution entry point, exposed via `[project.scripts]` in `pyproject.toml` as `gridworld = "gridworld_mdp.cli:main"` and invoked with `uv run gridworld ...`.

### 3.3 Strict Solver Independence (Version 1 vs. Version 2)
- `algorithms/value_iteration.py` (Version 1) and `algorithms/q_value_iteration.py` (Version 2) MUST be strictly independent solver implementations.
- The ONLY shared dependencies permitted between Version 1 and Version 2 are the read-only `TransitionModel` protocol (`typing.Protocol`), deterministic tie-breaking/convergence utilities, and immutable result dataclasses defined in `algorithms/common.py`.
- **Mandatory V2 Constraint**:
  - Version 2 MUST iterate directly on the action-value table $Q_k(s, a)$ via the Q-Bellman optimality operator.
  - Version 2 derives $V^*(s) = \max_{a \in A(s)} Q^*(s, a)$ and $\pi^*(s) = \arg\max_{a \in A(s)} Q^*(s, a)$ directly from its own converged $Q^*$.
  - Version 2 MUST NEVER import `value_iteration.py` and MUST NEVER compute Q-values post-hoc from Version 1's $V^*$.

---

## 4. Canonical Mathematical Semantics (UC Berkeley CS188 Standard)

### 4.1 Grid Topology & Coordinate Single Source of Truth (`env/grid_spec.py`)
- **Grid Dimensions**: $3 \text{ rows} \times 4 \text{ columns} = 12 \text{ cells}$.
- **Domain Coordinate System**: 1-based `(col, row)` integer tuples:
  - `col in {1, 2, 3, 4}` (left/West to right/East)
  - `row in {1, 2, 3}` (bottom/South to top/North)
- **Canonical Cell Roles**:
  - `(1, 1)`: Start state (bottom-left)
  - `(4, 3)`: Positive Terminal state (`+1.0` exit reward, top-right)
  - `(4, 2)`: Negative Terminal state (`-1.0` exit reward)
  - `(2, 2)`: Impassable Wall (not a valid agent state)
- **State Cardinality**:
  - 12 total grid cells: **11 reachable states** (9 non-terminal states + 2 terminal states) and 1 impassable wall `(2, 2)`.
  - Plus 1 virtual post-exit absorbing state $s_{\perp}$ whose value is identically $V(s_{\perp}) = 0.0$.
- **Coordinate SSOT Rule**:
  - ALL domain, environment, algorithm, and experiment modules MUST represent states strictly as 1-based `(col, row)` tuples.
  - Flat matrix indices `0..11` (row-major by `(row, col)` from `(1,1)` to `(4,3)`) and Matplotlib `(x, y)` plotting coordinates MUST be computed and converted **ONLY** inside `env/grid_spec.py`.
  - Canonical row-major index mapping (`idx = (row - 1) * 4 + (col - 1)`):
    - `0: (1,1)`, `1: (2,1)`, `2: (3,1)`, `3: (4,1)`
    - `4: (1,2)`, `5: (2,2) [WALL]`, `6: (3,2)`, `7: (4,2) [-1.0]`
    - `8: (1,3)`, `9: (2,3)`, `10: (3,3)`, `11: (4,3) [+1.0]`

### 4.2 Action Space & Deterministic Tie-Breaking
- **Non-Terminal Legal Actions**: `("N", "S", "W", "E")`.
- **Terminal Legal Action**: `("EXIT",)` exclusively for `(4, 3)` and `(4, 2)`.
- **Wall Cell `(2, 2)`**: No legal actions.
- **Deterministic Tie-Breaking Order**: Whenever multiple actions in a non-terminal state achieve the exact same optimal value (within floating-point comparison rules), policy extraction MUST select the first optimal action in the canonical priority order:
  `("N", "E", "S", "W")`.
  Set or arbitrary dictionary iteration ordering is strictly forbidden.

### 4.3 Stochastic Transition Dynamics
- **Default Noise**: `noise = 0.2`.
  - Intended direction probability: $1 - \text{noise} = 0.8$.
  - Perpendicular-left slip probability: $\text{noise} / 2 = 0.1$.
  - Perpendicular-right slip probability: $\text{noise} / 2 = 0.1$.
- **Perpendicular Orientation Mapping**:
  - Intended `N` $\rightarrow$ left `W`, right `E`
  - Intended `S` $\rightarrow$ left `E`, right `W`
  - Intended `E` $\rightarrow$ left `N`, right `S`
  - Intended `W` $\rightarrow$ left `S`, right `N`
- **Wall & Boundary Collision Rule**: If an executed displacement steps outside `col in {1,2,3,4}`, `row in {1,2,3}`, or lands on the wall `(2, 2)`, the agent stays in its current state $s$, and that transition probability mass is accumulated onto $T(s, a, s)$.

### 4.4 Terminal State Semantics (CS188 Exit-Action Model — Mandatory)
- **Entering a Terminal State**: Moving from a non-terminal state $s$ into `(4, 3)` or `(4, 2)` yields the step `living_reward` (`0.0` by default; configurable e.g. `-0.03`), NOT the terminal reward.
- **Exiting a Terminal State**:
  - From `(4, 3)`, the sole legal action is `EXIT`, yielding reward $R((4, 3), \text{EXIT}, s_{\perp}) = +1.0$ with probability $1.0$ into the absorbing state $s_{\perp}$.
  - From `(4, 2)`, the sole legal action is `EXIT`, yielding reward $R((4, 2), \text{EXIT}, s_{\perp}) = -1.0$ with probability $1.0$ into the absorbing state $s_{\perp}$.
  - The absorbing end state $s_{\perp}$ has fixed value $V(s_{\perp}) = 0.0$ and no outgoing Bellman updates.
- **Zero Initialization ($k = 0$)**:
  - $V_0(s) = 0.0$ for all 11 reachable states $s$ (including `(4, 3)` and `(4, 2)`).
  - $Q_0(s, a) = 0.0$ for all legal `(s, a)` pairs, explicitly including $Q_0((4, 3), \text{EXIT}) = 0.0$ and $Q_0((4, 2), \text{EXIT}) = 0.0$.
- **Synchronous Bellman Optimality Operators**:
  - **Version 1 (Value Iteration)**:
    $$V_{k+1}(s) = \max_{a \in A(s)} \sum_{s'} T(s, a, s') \Big[ R(s, a, s') + \gamma V_k(s') \Big]$$
    with $V_k(s_{\perp}) \equiv 0.0$ at all iterations $k \ge 0$.
  - **Version 2 (Q-Value Iteration)**:
    $$Q_{k+1}(s, a) = \sum_{s'} T(s, a, s') \Big[ R(s, a, s') + \gamma \max_{a' \in A(s')} Q_k(s', a') \Big]$$
    with $\max_{a' \in A(s_{\perp})} Q_k(s_{\perp}, a') \equiv 0.0$ at all iterations $k \ge 0$.
  - Both solvers MUST perform **synchronous** (batch/Jacobi-style) backups: iteration $k+1$ reads exclusively from iteration $k$ without in-place mutation during the sweep.

### 4.5 Mandatory Reference Trace Verification Benchmarks
For default Mode A parameters ($\gamma = 0.9$, $\text{noise} = 0.2$, $\text{living\_reward} = 0.0$), both Version 1 and Version 2 (via $V_k(s) = \max_a Q_k(s, a)$) MUST reproduce the exact CS188 trace values (verified in `pytest` without relaxed tolerances):
- **$k = 1$**:
  - $V_1(4, 3) = 1.0$
  - $V_1(4, 2) = -1.0$
  - All 9 non-terminal reachable states $= 0.0$
- **$k = 2$**:
  - $V_2(3, 3) = 0.72$
  - Terminals remain $V_2(4, 3) = 1.0$, $V_2(4, 2) = -1.0$
  - All other 8 non-terminal reachable states $= 0.0$
- **$k = 3$**:
  - $V_3(3, 3) = 0.7848$
  - $V_3(2, 3) = 0.5184$
  - $V_3(3, 2) = 0.4284$
  - Terminals remain $V_3(4, 3) = 1.0$, $V_3(4, 2) = -1.0$
  - All other 6 non-terminal reachable states $= 0.0$

### 4.6 Dual Convergence Criterion (Strict AND Condition, $k \ge 1$)
Let $X_k$ denote the iterate array over all reachable states (V1) or all legal `(s, a)` pairs (V2). Starting at $k \ge 1$, convergence is checked after computing $X_{k+1}$ from $X_k$:
1. **Absolute Change**:
   $$\Delta_{\text{abs}} = \max |X_{k+1} - X_k| \le 10^{-8}$$
2. **Safe Relative Percentage Change**:
   $$\Delta_{\text{rel}} = \max \left( \frac{|X_{k+1} - X_k|}{\max(|X_{k+1}|, 10^{-12})} \times 100\% \right) \le 10^{-6}\%$$

- **AND Condition**: Iteration terminates cleanly as converged if and only if **BOTH** $\Delta_{\text{abs}} \le 10^{-8}$ **AND** $\Delta_{\text{rel}} \le 10^{-6}\%$ hold simultaneously.
- A configurable `max_iterations` safety cap MUST be enforced; if hit prior to satisfying both conditions, the solver MUST record `converged=False` and log an explicit warning.

### 4.7 Mode B — Model-Based RL (`TC -> TP`)
- **Transition Estimation**:
  - Maintain integer transition counts `TC[a, s, s']` over the $12 \times 12$ cell space for each directional action $a \in \{\text{N}, \text{S}, \text{W}, \text{E}\}$.
  - Normalize into empirical transition probabilities:
    $$TP[a, s, s'] = \frac{TC[a, s, s']}{\sum_{s''} TC[a, s, s'']}$$
  - **Zero-Count Guard**: If $\sum_{s''} TC[a, s, s''] == 0$ for any reachable non-terminal `(s, a)` pair (possible under trajectory sampling), the row MUST safely yield `0.0` probabilities (no `NaN`/`ZeroDivisionError`) and log an explicit diagnostic warning.
- **Sampling Modes**:
  1. **Primary Sampling Mode (Uniform State-Action Sampling)**: Collect exactly $N$ simulated transitions per reachable non-terminal `(s, a)` pair ($9 \text{ states} \times 4 \text{ actions} = 36$ pairs, total $36N$ samples).
  2. **Optional Comparison Mode (Random Trajectory Sampling)**: Roll out episodic trajectories starting from `(1, 1)` until `EXIT` or a configurable episode step cap.
- **Mandatory $12 \times 12$ Matrix Exports**:
  - Export four $12 \times 12$ matrices—one each for `N`, `S`, `W`, and `E`—for both `TC` and `TP` (8 matrices per Mode B run), ordered by canonical row-major index `0..11` (`(1,1)` through `(4,3)`).
  - Rows corresponding to the wall `(2, 2)` (index `5`) and terminal states `(4, 2)` (index `7`) and `(4, 3)` (index `11`) MUST contain `0.0` in numeric arrays and MUST be clearly annotated (e.g., `WALL` and `TERMINAL (EXIT-ONLY)`) in Markdown table exports.
- **Protocol Parity**: Terminal `EXIT` transitions and rewards in `EmpiricalTransitionModel` follow the canonical exit-action specification so Version 1 and Version 2 operate identically across Mode A and Mode B through the `TransitionModel` protocol.

### 4.8 Strict Determinism
- Unseeded randomness (`random` module or legacy global `np.random.*` state) is strictly forbidden.
- Every stochastic operation (`env/simulator.py`, `env/empirical_model.py`, `experiments/monte_carlo_eval.py`) MUST use an explicit `np.random.Generator` created via `np.random.default_rng(seed)` where `seed` originates from the frozen YAML configuration.

---

## 5. Visualization, Reporting & Pandoc Rules

- **Headless Backend**: Always configure Matplotlib with the non-interactive `"Agg"` backend (`matplotlib.use("Agg")`) before importing `matplotlib.pyplot` in visualization modules and test setups.
- **Dual Figure Export**: Every generated figure MUST be exported in **BOTH** formats:
  - Vector `.svg` under `outputs/figures/svg/<figure_name>.svg`
  - Raster 300 DPI `.png` under `outputs/figures/png/<figure_name>.png`
- **Resource Hygiene**: Always call `plt.close(fig)` immediately after saving every figure.
- **Pandoc & `.docx` Target**:
  - The auto-generated `outputs/report.md` MUST embed relative `.svg` paths by default (with a configuration toggle supporting `.png`), targeting clean Windows 11 conversion via `pandoc` + Inkscape to `.docx`.

---

## 6. Mandatory Definition of Done (Verification Gate)

Before declaring **any** implementation task, refactor, or milestone complete, the agent MUST execute all three verification commands in PowerShell and confirm zero failures:

1. `uv run pytest -v` — 100% of unit, trace, and integration tests pass.
2. `uv run ruff check .` — Zero lint warnings or errors.
3. `uv run ruff format --check .` — 100% formatting compliance.

**Zero-Tolerance Integrity Rules**:
- NEVER fabricate, paraphrase, or infer unrun test/lint outputs.
- NEVER delete, comment out, or `@pytest.mark.skip` failing tests to make a suite appear green.
- NEVER relax or widen numerical tolerances (such as CS188 $k=1,2,3$ exact benchmarks or the $10^{-8}$ / $10^{-6}\%$ convergence thresholds) to bypass a mathematical discrepancy.
