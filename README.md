[![DOI](https://zenodo.org/badge/github/1489828606.svg)](https://doi.org/10.5281/zenodo.25011230)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-black?logo=github&logoColor=white)](https://github.com/Jyothi02-526/EnergyGPT-Edge)
# EnergyGPT-Edge

## Predictive Power-Aware Traffic Steering for Battery-Constrained Edge-IoT Networks

EnergyGPT-Edge is an intelligent deep learning framework designed to optimize energy consumption, network performance, and traffic management in battery-constrained Edge-IoT networks.

The framework integrates Gated Recurrent Unit (GRU) networks, adaptive feature fusion, multi-task prediction, and intelligent traffic steering to improve network reliability, energy efficiency, and device lifetime.

## Project Overview

Edge-IoT networks face several challenges, including limited battery capacity, network congestion, packet loss, communication delays, and inefficient resource utilization.

EnergyGPT-Edge addresses these challenges by analyzing network conditions, predicting future network behavior, and dynamically selecting suitable gateways and communication strategies.

## Objectives

- Optimize energy consumption in Edge-IoT devices.
- Improve network lifetime and battery utilization.
- Reduce network congestion and communication delays.
- Improve packet delivery ratio and network throughput.
- Enable predictive and adaptive traffic steering.
- Evaluate performance against existing traffic steering methods.

## Key Features

- Multi-branch GRU-based prediction architecture.
- Adaptive feature fusion mechanism.
- Multi-task regression and risk prediction.
- Battery-aware traffic management.
- Dynamic gateway selection.
- Intelligent congestion management.
- Adaptive transmission strategies.
- Deep Reinforcement Learning-based baseline.
- Multiple network evaluation scenarios.
- Automated performance analysis.
- Statistical significance testing.
- Ablation study and comparative evaluation.
- High-resolution performance visualization.
- CPU-compatible implementation.

## System Architecture

The EnergyGPT-Edge framework consists of the following stages:

1. Edge-IoT Network Environment
2. Network Data Collection
3. Temporal Feature Extraction
4. Multi-Branch GRU Architecture
5. Adaptive Feature Fusion
6. Network Performance and Risk Prediction
7. Power-Aware Traffic Steering
8. Gateway Selection and Transmission
9. Performance Evaluation and Feedback

## Proposed Methodology

### 1. Network Environment

The network simulation environment consists of multiple battery-powered IoT nodes communicating through three gateways.

The environment monitors battery status, traffic conditions, packet queues, transmission activity, and gateway congestion.

### 2. Feature Extraction

The framework processes historical network information to capture temporal relationships and identify changes in network behavior.

The extracted features support energy-aware and congestion-aware decision-making.

### 3. Multi-Branch GRU Architecture

The prediction model uses four GRU branches to process different groups of network features.

The GRU architecture captures temporal dependencies and supports future network condition prediction.

### 4. Adaptive Feature Fusion

The adaptive fusion mechanism combines information from multiple GRU branches using learned feature weights.

This enables the framework to prioritize relevant network information during prediction.

### 5. Multi-Task Prediction

The prediction architecture consists of:

- Three regression outputs.
- Three risk prediction outputs.
- Shared temporal feature representations.
- Adaptive feature fusion.

The predicted regression outputs support traffic steering and gateway selection, while risk outputs provide additional network condition information.

### 6. Intelligent Traffic Steering

The traffic steering mechanism evaluates predicted network conditions and selects appropriate gateways and transmission strategies.

The framework considers energy consumption, traffic conditions, congestion, and network feedback during decision-making.

### 7. Performance Evaluation

The system evaluates network performance across multiple scenarios, network sizes, and traffic steering methods.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning model development |
| NumPy | Numerical computation |
| Pandas | Data processing and analysis |
| SciPy | Statistical analysis |
| Matplotlib | Performance visualization |
| GRU | Temporal feature extraction |
| DQN | Reinforcement learning baseline |
| Pytest | Software testing |

## Project Structure

    EnergyGPT-Edge/
    |
    |-- energygpt_edge/
    |   |-- __init__.py
    |   |-- core.py
    |
    |-- tests/
    |   |-- test_core.py
    |
    |-- validation/
    |   |-- README.txt
    |   |-- smoke.log
    |   |-- smoke_runs.csv
    |
    |-- main.py
    |-- requirements.txt
    |-- README.md

## File Description

| File | Description |
|---|---|
| main.py | Model training, simulation, evaluation, and visualization |
| core.py | Network environment, prediction models, and traffic steering algorithms |
| requirements.txt | Required Python dependencies |
| test_core.py | Core functionality testing |
| smoke.log | Initial execution validation log |
| smoke_runs.csv | Initial network evaluation results |
| README.md | Project documentation |

## System Requirements

- Operating System: Windows, Linux, or macOS
- Python: 3.11 recommended
- Processor: CPU
- GPU: Not required
- Internet connection: Required for initial dependency installation

## Installation

### Step 1: Open the Project Directory

    cd EnergyGPT-Edge

### Step 2: Create a Virtual Environment

    python -m venv venv

### Step 3: Activate the Virtual Environment

Windows:

    venv\Scripts\activate

Linux or macOS:

    source venv/bin/activate

### Step 4: Install Dependencies

    pip install -r requirements.txt

## How to Run the Project

### Demo Mode

Run a basic evaluation:

    python main.py --mode demo

### Standard Mode

Run an extended network performance evaluation:

    python main.py --mode standard

### Full Mode

Run the complete comparative evaluation with multiple network configurations and ablation studies:

    python main.py --mode full

### Quick Execution

Run a short execution test:

    python main.py --mode demo --steps 20

### Custom Output Directory

    python main.py --mode demo --output results

### Ablation Study

    python main.py --mode standard --ablation

### Unit Testing

    python -m pytest -q

## Execution Modes

| Configuration | Demo | Standard | Full |
|---|---:|---:|---:|
| IoT Nodes | 20 | 50, 100 | 50, 100, 150, 200 |
| Default Simulation Steps | 100 | 1000 | 1000 |
| Training Epochs | 3 | 25 | 50 |
| Repetitions | 1 | 3 | 10 |
| Network Scenarios | 5 | 5 | 5 |
| Ablation Study | Optional | Optional | Enabled |

Full mode is configured to execute 2,600 simulation runs.

## Network Configuration

| Parameter | Configuration |
|---|---|
| Network Area | 100 m x 100 m |
| Number of Gateways | 3 |
| Simulation Interval | 100 ms |
| Node Queue Capacity | 50 packets |
| Gateway Queue Capacity | 100 packets |
| Maximum Retries | 2 |
| Historical Window | 12 steps |
| Prediction Horizon | 1 step |
| Communication | Direct node-to-gateway |
| Execution Platform | CPU |

## Network Evaluation Scenarios

### Low Traffic

Evaluates network performance under normal, low-traffic conditions.

### Burst Traffic

Evaluates network behavior during sudden increases in packet transmission.

### Network Congestion

Analyzes traffic steering and gateway selection under congested network conditions.

### Dense Deployment

Evaluates network scalability with different numbers of IoT devices.

### Battery-Constrained Environment

Analyzes energy consumption and traffic steering under battery limitations.

## Comparative Methods

EnergyGPT-Edge is evaluated against the following methods:

- SGR
- EAR
- CAER
- QAR
- RLER
- EnergyGPT-Edge

The RLER baseline uses a trained Deep Q-Network for gateway selection.

## Ablation Study

The framework includes seven ablation configurations to evaluate the contribution of individual components.

| Configuration | Description |
|---|---|
| no_battery | Battery-related feature removal |
| no_traffic | Traffic-related feature removal |
| no_congestion | Congestion-related feature removal |
| fixed_fusion | Fixed feature fusion |
| no_energy | Energy-aware decision component removal |
| no_feedback | Dynamic feedback removal |
| no_actions | Adaptive transmission action removal |

## Performance Evaluation Metrics

The framework evaluates the following network performance metrics:

- Remaining Battery Energy
- Battery Energy Relative to Initial Capacity
- Packet Delivery Ratio (PDR)
- Average Communication Delay
- Network Throughput
- Successful Radio Admission Ratio (SSR)
- Network Lifetime
- Energy per Packet
- Network Fairness
- Energy Fairness
- Packet Retransmission

## Statistical Analysis

The performance evaluation includes:

- Mean and standard deviation.
- Paired Wilcoxon signed-rank test.
- Holm multiple-comparison correction.
- Paired mean-difference confidence intervals.
- Rank-biserial effect size.
- Comparative performance analysis.

Statistical comparisons require multiple paired evaluation runs.

## Output Files

The execution results are stored in the outputs directory by default.

    outputs/
    |
    |-- predictor_False.pt
    |-- predictor_True.pt
    |-- dqn.pt
    |-- training.csv
    |-- predictions.csv
    |-- runs.csv
    |-- traces.csv
    |-- summary.csv
    |-- statistics.csv
    |-- Performance Charts (.png)
    |-- Performance Charts (.pdf)

## Output Description

| Output | Description |
|---|---|
| predictor_False.pt | Adaptive fusion prediction model |
| predictor_True.pt | Fixed fusion prediction model |
| dqn.pt | Trained reinforcement learning model |
| training.csv | Model training and validation records |
| predictions.csv | Actual and predicted network values |
| runs.csv | Individual network evaluation results |
| traces.csv | Interval-wise network performance records |
| summary.csv | Aggregated performance metrics |
| statistics.csv | Statistical comparison results |
| PNG Files | High-resolution performance charts |
| PDF Files | Performance visualization reports |

## Performance Visualization

The framework provides graphical analysis for:

- Battery energy utilization.
- Packet delivery ratio.
- Communication delay.
- Network throughput.
- Successful radio admissions.
- Network lifetime.
- Energy per packet.
- Network fairness.
- Energy fairness.
- Retransmission performance.

Performance charts are exported in PNG and PDF formats, with PNG charts saved at 600 DPI.

## Data Processing and Model Training

The framework uses network simulation episodes for model training, validation, and testing.

The prediction model follows the following data partition:

| Partition | Episodes |
|---|---:|
| Training | 7 |
| Validation | 2 |
| Testing | 1 |

The DQN model is trained using five separate network episodes.

No external dataset or API is required.

## Implementation Notes

- The network environment uses interval-based packet transmission.
- Low-power transmission uses a simplified energy consumption model.
- Packet aggregation accounts for communication header savings.
- Network lifetime is measured using the 20% node depletion threshold.
- Pending packets are considered in packet delivery ratio calculations.
- Successful radio admission is measured separately from end-to-end packet delivery.
- Network configurations are managed through Python.
- The framework operates in a simulation environment rather than a live IoT deployment.
- Full-scale performance results can be obtained by executing full mode.

## Advantages

- Predictive network management.
- Energy-aware traffic steering.
- Adaptive gateway selection.
- Integrated deep learning architecture.
- Multi-scenario network evaluation.
- Scalable network configuration.
- Automated performance reporting.
- Reproducible comparative evaluation.
- CPU-compatible execution.

## Applications

- Edge Computing
- Internet of Things
- Wireless Sensor Networks
- Smart Agriculture
- Smart Cities
- Industrial IoT
- Battery-Powered Monitoring Systems
- Intelligent Network Management
- Energy-Aware Communication Systems

## Future Enhancements

- Integration with physical IoT devices.
- Real-time network monitoring.
- Multi-hop communication support.
- Advanced wireless communication protocols.
- Hardware-based performance validation.
- Cloud and edge platform integration.
- Dynamic network topology management.
