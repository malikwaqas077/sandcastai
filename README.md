# SandCastAI

**Industrial AI and process optimisation for reclaimed foundry sand.** Dashboard: `python -m streamlit run app.py`.

I built this demo for the University of Wolverhampton x Vanguard Foundry KTP
(Industrial AI and Process Optimisation Specialist). All data is synthetic. The foundry, batches, lab
results, machines, prices and process effects are invented. I have no knowledge of Vanguard Foundry's real
operations. The point is to show the KTP approach working end to end.

The KTP brief is about setting up sensors, testing and data infrastructure, then using AI to predict and
control sand quality, optimise binder additions and route sand to the right core machines. SandCastAI maps
those requirements onto a compact production-style workflow:

```
sensor + lab data -> batch passport -> strength/risk models -> blend optimiser -> release / adjust / divert
       |                    |                 |                    |
       v                    v                 v                    v
  moisture, ADV,       certification     learned defect       reclaimed/new
  LOI, fines,          checks and        drivers from         sand ratio,
  permeability         traceability      history              resin level
```

## What each part does

| Part | File | What it does |
|---|---|---|
| **Synthetic sand history** | `sandcastai/data.py` | Generates sensor and lab records for reclaimed sand batches: moisture, fines, ADV, LOI, permeability, grain shape, temperature, humidity, resin ratio, core type and machine. Hidden effects are planted so the model has real patterns to find. |
| **Predictive models** | `sandcastai/models.py` | Trains a strength regressor, defect-risk classifier and anomaly detector on held-out synthetic history. |
| **Blend optimiser** | `sandcastai/optimise.py` | Searches reclaimed/new sand and resin settings to find a low-cost feasible blend that meets predicted strength and defect-risk limits. |
| **Batch passport** | `sandcastai/engine.py` | Scores live batches, applies lab certification limits and creates a release/adjust/divert decision. |
| **Dashboard** | `app.py` | Streamlit app with numbered tabs for batch release, blend optimisation, sensor/lab data, learning from history and KTP roadmap. |
| **Tests** | `tests/test_engine.py` | Verifies that the model learns the planted effects, the optimiser finds feasible routes and certification flags are present. |

## Results

Synthetic history: 2,600 batches. Held-out test set: 624 later batches.

| Measure | Result |
|---|---:|
| 1-hour strength mean absolute error | **10.0 MPa** |
| Defect-risk ROC AUC | **0.876** |
| Defect classification accuracy | **95.2%** |
| Pytest checks | **4 passed** |

The generator hides practical process effects: high reclaim can work, but only inside a narrower moisture,
fines, ADV and resin window; complex cores are less forgiving; and one machine drifts when fines rise.
The model learns these effects from the synthetic history and exposes the strongest drivers in the dashboard.

## Run it

```bash
pip install -r requirements.txt
python -m streamlit run app.py --server.port 8614 --server.headless true
python -m pytest -q
```

## What a real KTP would add

* Direct data connections to sand laboratory instruments, machine controls, PLC/SCADA or OPC UA feeds.
* A proper data-quality stage before any model controls production decisions.
* Designed experiments with reclaim level, resin addition, Part 1:Part 2 ratio, temperature and additives.
* Traceability from sand batch to core shop result, casting defects, machining outcome, energy and carbon.
* Operator-facing controls, SOPs and training so the system can be owned by Vanguard staff after the KTP.

## Licence

MIT
