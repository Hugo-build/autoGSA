# autoGSA

<p align="center">
  <img src="asset/HAIL_flowChart.png" alt="Human-AI-in-the-loop GSA framework" width="420">
</p>

An agent skill for **active-learning surrogate-based global sensitivity analysis (GSA)**.
It lets an LLM coding agent take a simulator and a set of uncertain inputs, and return a
ranked, validated list of what drives the output, as a reproducible HTML/JSON report.

The method follows the Human-AI-in-the-loop framework of
Ma, Li & Xing (2026), *Human-AI-in-the-loop global sensitivity analysis framework for marine
engineering systems*, J. Phys.: Conf. Ser. 3355 012007,
[doi:10.1088/1742-6596/3355/1/012007](https://doi.org/10.1088/1742-6596/3355/1/012007).

```
simulator ─► LHS start ─► Gaussian-process surrogate ─► acquisition over candidate pool ─► new run ─┐
   ▲                                                                                               │
   └───────────────────────────────────────────────────────────────────────────────────────────────┘
held-out test set → R², MAE, RMSE      Sobol checkpoints → stability      final S1/ST + bootstrap CI
reference check (analytical / direct Monte Carlo) → agent-written interpretation → report.html
```

<p align="center">
  <img src="asset/flowChart_sgsa.png" alt="Surrogate-based GSA workflow" width="640">
</p>

## What's inside

| Path | |
|---|---|
| [`.claude/skills/surrogate-gsa/SKILL.md`](.claude/skills/surrogate-gsa/SKILL.md) | The skill: the step-by-step workflow the agent follows |
| `.claude/skills/surrogate-gsa/scripts/` | `run_gsa.py`, `render_report.py` and the `autogsa` engine (GPR, acquisitions, Sobol) |
| `.claude/skills/surrogate-gsa/examples/` | Three worked case studies from the paper and VolturnUS-S examples |
| [OpenFAST active Kriging results](.claude/skills/surrogate-gsa/examples/openfast_volturnus_ak/README.md) | Final report, checkpoint history and reusable peak bending predictor |
| [OpenFAST time-domain example](projects/openfast_volturnus/problem.md) | TurbSim wind and JONSWAP waves on VolturnUS-S using the mcFAST CLI |
| `.claude/skills/surrogate-gsa/templates/project/` | Starting point for a new project |
| `.claude/skills/surrogate-gsa/references/` | Methodology, case-study guide, file contracts |
| `.agents/skills/surrogate-gsa` | Symlink to the same skill for Codex and other agents |
| `runs/<case>/latest/` | Rendered reports of the three case studies |
| [`AGENTS.md`](AGENTS.md) | Instructions for any coding agent working in this repository |

## Case studies

| | Ishigami | Ten-bar truss | Mass–spring–damper |
|---|---|---|---|
| Model | analytical, strongly nonlinear | linear-elastic FE solve | forced SDOF ODE (RK4) |
| Inputs | 3 | 6 | 5 |
| Model runs for the surrogate | 150 | 75 | 150 |
| Held-out R² | 0.932 | 0.99998 | 0.976 |
| Max \|Sobol index error\| vs reference | 0.071 | 0.001 | 0.036 |
| Total-effect ranking matches reference | ✓ | ✓ | ✓ |

Reports: `runs/ishigami/latest/report.html`, `runs/ten_bar_truss/latest/report.html`,
`runs/mass_spring_damper/latest/report.html` (download and open them in a browser).

## Quick start

### Try autoGSA with OpenCode (recommended)

We recommend OpenCode for a first try. This open-source coding agent discovers the
surrogate-gsa skill in this repository and can walk you through a worked example.

1. Install [OpenCode](https://opencode.ai/docs/) and [uv](https://docs.astral.sh/uv/).
2. From the repository root, run `uv sync`, then `opencode`.
3. In OpenCode, type `/models` and select **Big Pickle** if it is listed. OpenCode offers
   this hosted model free for a limited time and says collected data may be used to
   improve it. The bundled Ishigami example uses public code and data, making it a good
   first exercise. [OpenCode model pricing and privacy](https://opencode.ai/docs/console/models/)
4. Try this prompt in OpenCode.

   > Use the surrogate-gsa skill to walk me through the bundled Ishigami example.
   > Read its latest results.json, explain which inputs drive the output, and show me
   > how the results reveal an interaction.

### Run the example from the command line

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run .claude/skills/surrogate-gsa/scripts/run_gsa.py --project .claude/skills/surrogate-gsa/examples/ishigami
uv run .claude/skills/surrogate-gsa/scripts/render_report.py --run runs/ishigami/<run id> --tests
uv run python -m unittest discover -s .claude/skills/surrogate-gsa/tests
```

The new report shows as "Awaiting interpretation" until the agent writes `notes.json` for that run.

## Using an agent with your own simulator

Open the repository in OpenCode, Claude Code, Codex or another agent that reads `AGENTS.md` and skills, then
describe your problem. For example:

> I have a mooring line FE model in `my_model/run.py`. The inputs are pretension (normal, 500 ± 50 kN),
> stiffness (lognormal, mean 2 GN, CoV 0.1) and current speed (uniform 0.2–1.0 m/s). Find which
> ones drive the peak line tension, with about 100 model runs.

The agent creates `projects/<name>/` from the template, wraps your simulator in `model.py`, picks the
closest case study's settings, runs the study, checks it, writes the interpretation and renders the report.

## Method summary

- **Surrogate:** Gaussian-process regression with a Matérn-5/2 ARD kernel and a fixed nugget,
  unit-hypercube inputs and standardised outputs (optionally on log y). Built on scikit-learn.
- **Active learning:** maximum variance, variance-impact-distance, or log-amplitude acquisition over a
  discrete candidate pool.
- **Sobol indices:** S1 (Saltelli 2010) and ST (Jansen) on a scrambled Sobol QMC pick-freeze design,
  with paired-row bootstrap intervals. Built-in and [SALib](https://salib.readthedocs.io) back-ends
  are available, and each run cross-checks one against the other.
- **Validation:** model physics checks, held-out accuracy, checkpoint stability, comparison with a
  reference, and unit tests.

Inputs may be uniform, lognormal (arithmetic mean and CoV) or normal, and are assumed independent.

## Citation

If you use autoGSA in your work, please cite:

> Ma Y, Li L and Xing Y 2026 Human-AI-in-the-loop global sensitivity analysis framework for marine
> engineering systems. *J. Phys.: Conf. Ser.* **3355** 012007.
> [doi:10.1088/1742-6596/3355/1/012007](https://doi.org/10.1088/1742-6596/3355/1/012007)

```bibtex
@article{ma2026hail_gsa,
  author  = {Ma, Yu and Li, Lin and Xing, Yihan},
  title   = {Human-AI-in-the-loop global sensitivity analysis framework for marine engineering systems},
  journal = {Journal of Physics: Conference Series},
  volume  = {3355},
  pages   = {012007},
  year    = {2026},
  doi     = {10.1088/1742-6596/3355/1/012007}
}
```

GitHub's "Cite this repository" button uses the same reference, from [`CITATION.cff`](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
