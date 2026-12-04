# polymer-fusion-framework

Simulation and analysis code for fusion-plasma questions, with a polymer-correction term (from loop-quantum-gravity-inspired models) applied to fusion cross-sections and a set of reactor-design and cost-analysis scripts. Most of the code lives in `polymer-induced-fusion/`.

**Status: simulation and screening tools. No polymer-enhanced fusion effect has been demonstrated.** Results depend on the polymer-correction model, which is an assumption of this repo, and on the plasma, materials and cost inputs chosen by the author. The earlier README reported "world record" confinement times, "grid parity", and trillion-dollar revenue potential. Those figures are outputs of the models under chosen inputs. They are not measurements, market data or validated performance, and they have been removed from this README. Treat the docs in `polymer-induced-fusion/` (many with "breakthrough" in the title) the same way.

## What is here

- **Polymer-enhanced cross-sections:** modified reaction-rate models with energy-dependent correction factors.
- **Reactor performance:** confinement, power balance and magnetic-configuration models.
- **Materials and engineering:** HTS magnet, divertor and thermal-analysis models, mostly for screening.
- **Economics:** cost and revenue screening scripts, including antimatter-production cost analysis. These use assumed prices and efficiencies.

## Setup

```bash
pip install -r polymer-induced-fusion/requirements.txt
```

## Running

Run these from inside `polymer-induced-fusion/`:

```bash
cd polymer-induced-fusion
python hts_materials_simulation.py
python plan_b_polymer_fusion.py
python plan_a_complete_demonstration.py

# Optional: compile the LaTeX write-up
python compile_latex_writeup.py
```

## Limitations

- The polymer correction is a model term. The repo does not establish its size or existence.
- Confinement, power and cost figures depend on the chosen plasma parameters, materials data and market assumptions.
- Economic results (cost per kWh, revenue, market share) are illustrative screening outputs, not forecasts.
- Engineering results (magnets, divertors, thermal loads) have not been checked against design standards.

## Licence

No LICENSE file is included in this repository yet, so no licence terms are currently stated.
