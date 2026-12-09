# EnergyGPT-Edge
Predictive power-aware traffic steering for battery-constrained Edge-IoT. Synthetic interval-driven packet simulation, four GRU branches with learned fusion, three regression and three risk outputs, adaptive steering, five baselines including trained DQN, and paired statistical evaluation.

## Run
Python 3.11 recommended. From repository root:
```bash
pip install -r requirements.txt
python main.py --mode demo
python main.py --mode standard
python main.py --mode full
python -m pytest -q
```
Use `--steps 20` for a short smoke run, `--ablation` to include seven variants, and `--output PATH` to change output location. Full mode runs 2,600 simulations including ablations. CPU execution; no external datasets or APIs. Outputs include checkpoints, held-out predictions, training logs, per-run metrics, traces, summary tables, paired Wilcoxon tests with global Holm correction, paired mean-difference confidence intervals, rank-biserial effects and PNG/PDF charts.

## Model assumptions and limitations
The manuscript leaves several parameters unspecified. This implementation uses 100 ms intervals, a 100 m square, three fixed gateways, 50-packet node queues, 100-packet gateway queues, two retries, 12-step history and a one-step forecast. Training uses independent synthetic episodes (7 train, 2 validation, 1 held-out); DQN uses five separate episodes. Evaluation seeds are paired. The simulator uses interval-driven radio slots, not a full standards-compliant MAC or SimPy. Low-power mode is a simplified half-power energy approximation; aggregation models header savings. Direct paths only. Dense deployment is represented by node-count variation. Lifetime is time to 20% node depletion, right-censored at the horizon; use a longer `--steps` run for lifetime investigation. Pending packets count against PDR. SSR is successful radio admissions divided by transmission attempts, not end-to-end delivery. Battery is reported relative to nominal and initial energy. No manuscript result is hard-coded. Risk predictions are exported but steering primarily uses regression heads. The full research experiment has not been executed. Sensitivity sweeps, detailed prediction scores and dedicated figures beyond aggregate metric charts are not included. Configuration is in Python rather than YAML; CPU only. This is a research simulator, not deployment software.
