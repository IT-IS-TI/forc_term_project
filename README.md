# Safety-Critical Control of a Differential Drive Robot

Term project for the Fundamentals of Robot Control (FORC) course at Innopolis University.

## Project overview

This project compares four control methods under conflicting safety constraints:

- Nominal P-controller
- Standard CBF-QP
- Relaxed CBF-QP (R-CBF-QP)
- Hierarchical CBF-QP (H-CBF-QP)

We investigate constraint relaxation, QP infeasibility, local deadlocks, parameter sensitivity and the effects of discretization.

## Project files

- `CBF_Differential_Drive_Final.ipynb` - mathematical model, numerical experiments and results.
- `CBF_Interactive_Scenarios.py` - interactive simulation with nine predefined scenarios, adjustable parameters and optional A* path planning.
- `CBF_Scenario_Results.json` - numerical results of the scenarios.

## Installation

```bash
pip install numpy scipy matplotlib pandas pillow jupyter
```

## Usage

Open the Jupyter notebook and run its cells, or launch the interactive simulation locally:

```bash
cd term_project
python CBF_Interactive_Scenarios.py
```

The simulation allows users to add and remove obstacles, change the target position, adjust controller parameters and compare all four methods in real time.

## References

- Ames et al. (2017). Control Barrier Function Based Quadratic Programs for Safety Critical Systems.
- Ames et al. (2019). Control Barrier Functions: Theory and Applications.
- Lee et al. (2023). Hierarchical Relaxation of Safety-Critical Controllers: Mitigating Contradictory Safety Conditions with Application to Quadruped Robots.
