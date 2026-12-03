"""Render the VolturnUS-S refinement report from saved results."""

import argparse
from html import escape
import json
from pathlib import Path


def table(headers, rows):
    header = "".join(f'<th scope="col">{escape(cell)}</th>' for cell in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def render(output):
    result = json.loads((output / "results.json").read_text())
    studies = result["studies"]
    holdout = studies["bending"]["holdout_cases"]
    first, broad, refined = (row["n_train"] for row in studies["bending"]["checkpoints"])
    comparison = []
    sections = []
    for study, recorded in studies.items():
        label = "Peak bending moment" if study == "bending" else "Fatigue DEL"
        threshold = recorded["minimum_r2"]
        status = f"Meets {threshold:.2f} target" if recorded["accuracy_passed"] else f"Below {threshold:.2f} target"
        comparison.append((label, *(f"{row['r2']:.3f}" for row in recorded["checkpoints"]), status))
        errors = table(
            ("Training cases", "MAE (MN·m)", "RMSE (MN·m)"),
            ((str(row["n_train"]), f"{row['mae'] / 1e6:.2f}", f"{row['rmse'] / 1e6:.2f}")
             for row in recorded["checkpoints"]),
        )
        inputs = {item["sym"]: item["name"] for item in recorded["input_definition"]}
        indices = table(
            ("Input", "First order (S1)", "Total (ST)", "ST bootstrap interval"),
            ((inputs[row["sym"]], f"{row['s1']:.3f}", f"{row['st']:.3f}",
              f"{row['stlo']:.3f} to {row['sthi']:.3f}")
             for row in sorted(recorded["sobol"], key=lambda row: -row["st"])),
        )
        caveat = ("The bending sensitivity estimates remain provisional because the surrogate "
                  "missed the holdout target." if not recorded["accuracy_passed"] else
                  "The surrogate met the holdout target. The Sobol estimates have no direct RAFT reference.")
        model = escape(recorded["model_file"], quote=True)
        prior = escape(result["prior_run"], quote=True)
        sections.append(f"""<section>
<h2>{label}</h2>
<p>{caveat}</p>
<h3>Holdout errors</h3>
{errors}
<h3>Sobol estimates at {refined} training cases</h3>
{indices}
<p>Interaction share (1 − ΣS1) {recorded["interaction_share"]["estimate"]:.3f}.</p>
<p><a href="{model}">Saved fitted model</a> ·
<a href="../../raft_volturnus_{study}/{prior}/report.html">Original report</a></p>
</section>""")
    comparison_table = table(("Output", f"R² at {first}", f"R² at {broad}",
                              f"R² at {refined}", "Final status"), comparison)
    bounds = table(
        ("Input", "Lower bound", "Upper bound", "Unit"),
        ((row["name"], str(row["params"]["low"]), str(row["params"]["high"]), row["unit"])
         for row in studies["bending"]["input_definition"]),
    )
    content = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VolturnUS-S surrogate refinement</title>
<style>
body {{ font: 1.05rem/1.55 system-ui, sans-serif; color: #172736; margin: 2rem auto; max-width: 54rem; padding: 0 1rem; }}
table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
th, td {{ text-align: left; padding: .5rem; border-bottom: 1px solid #ccd8df; }}
th {{ background: #eef4f6; }}
h2 {{ margin-top: 2rem; }}
a {{ color: #075487; }}
</style>
</head>
<body>
<main>
<h1>VolturnUS-S surrogate refinement</h1>
<p>Both tower-base surrogates reuse {first} training cases, add {broad - first} full-domain
cases and {refined - broad} cases near rated wind speed (9.5–12.5 m/s), and use the same
{holdout} held-out conditions at every checkpoint.</p>
{comparison_table}
<p><a href="results.json">Refinement results</a> · <a href="samples.json">RAFT evaluations</a></p>
{"".join(sections)}
<h2>Scope</h2>
<p>The study uses independent uniform input distributions over the bounds below.
Fatigue DEL uses an illustrative Wöhler exponent of 4 and one reference cycle per second.
The Sobol bootstrap intervals cover sampling error on each fitted surrogate and exclude
surrogate prediction error. Frequency-grid convergence and OpenFAST comparison remain unverified.</p>
{bounds}
</main>
</body>
</html>
"""
    (output / "report.html").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Refinement run directory containing results.json")
    render(parser.parse_args().output)
