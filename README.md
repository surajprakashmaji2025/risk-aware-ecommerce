# Risk-Aware E-Commerce Recommendation Optimization

**Reinforcement Learning / AI Use Cases**

**Author:** Suraj Maji and Gowtham Kumar Rajasekaran  
**Environment:** Gymnasium Blackjack-v1  
**Algorithm:** Tabular Q-learning

## 1. Project Overview

This project studies how an automated decision engine determines whether to continue taking a risk or stop.

In an e-commerce scenario, the reinforcement learning agent represents a decision system that determines whether to display another recommendation or stop the recommendation sequence.

The experiment uses the Gymnasium Blackjack-v1 environment to simulate decision-making under uncertainty.

The project does not use actual customer data or measure real-world sales performance.

## 2. Business Interpretation

| Simulation Component | E-Commerce Interpretation |
|---|---|
| State | Customer interest and current shopping context |
| Hit | Display another recommendation |
| Stick | Stop displaying recommendations |
| Reward +1 | Successful outcome |
| Reward 0 | Neutral outcome |
| Reward -1 | Negative outcome or customer dissatisfaction |

These mappings represent a conceptual business interpretation of the simulation.

The agent learns when to continue recommending and when to stop, balancing potential benefits against the risk of customer dissatisfaction.

## 3. Reinforcement Learning Methodology

The project implements Tabular Q-learning, which stores the expected value of each action for a given state in a Q-table.

The agent gradually improves its decisions by interacting with the environment and updating its Q-values based on the rewards received.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Tabular Q-learning |
| Environment | Blackjack-v1 |
| Exploration strategy | Epsilon-greedy |
| Initial epsilon | 1.0 |
| Final epsilon | 0.05 |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 1.0 |
| Training seed | 42 |
| Training episodes | 100,000 |
| Evaluation episodes | 20,000 per policy |
| Evaluation epsilon | 0 |
| Moving average window | 5,000 episodes |

### Exploration Strategy

The epsilon-greedy strategy allows the agent to balance exploration and exploitation.

Initially, the agent selects actions randomly. As epsilon decreases, the agent increasingly selects actions based on the learned Q-values.

### Learning Rate

The learning rate determines how much newly received information influences the existing Q-values.

### Discount Factor

The discount factor determines the importance of future rewards. A value of 1.0 gives full importance to future rewards.

## 4. System Architecture

```text
Simulated Training Experience
             |
             v
    Gymnasium Environment
             |
             v
      Q-learning Training
             |
             v
       Learned Q-table
             |
             v
      Greedy Decision Policy
             |
             v
     Evaluation and Results
```

The Gymnasium environment generates training experience through interactions.

The agent updates the Q-table during training. After training, the learned policy is evaluated without further learning.

## 5. Evaluation Results

The model was trained using 100,000 episodes and evaluated using 20,000 independent episodes per policy.

The trained Q-learning policy was compared against a random baseline.

| Metric | Random Baseline | Q-learning |
|---|---:|---:|
| Average reward | -0.4004 | -0.0756 |
| Win rate | 27.975% | 41.855% |
| Loss rate | 68.015% | 49.415% |
| Draw rate | 4.010% | 8.730% |
| Bust rate | 31.300% | 21.505% |
| Hit rate (% of actions) | 50.3882% | 49.8082% |

### Key Findings

- Average reward improved by 0.3248.
- Win rate improved by 13.88 percentage points.
- Bust rate decreased by approximately 9.80 percentage points.
- Loss rate decreased by 18.60 percentage points.
- Hit frequency remained almost unchanged, suggesting more selective risk-taking.

The trained agent performed better than the random baseline.

However, both policies produced negative average rewards. Therefore, the improvement does not establish that the learned policy is optimal.

## 6. Learning Curves and Policy Visualization

The following visualizations were generated during the original notebook execution:

- Average reward learning curve
- Win-rate learning curve
- Epsilon decay graph
- Random versus Q-learning evaluation comparison
- Learned policy with usable ace
- Learned policy without usable ace

The learning curves use a 5,000-episode moving average to reduce short-term fluctuations and show the overall learning trend.

The policy visualizations show the preferred action learned by the agent for different state combinations.

All saved graphs and displayed result tables are available inside `Project3_Actual_Outputs.zip`.

## 7. Repository Structure

```text
Repository/
|
|-- README.md
|-- train.py
|-- requirements.txt
|-- project3_q_learning.ipynb
|-- Project3_Actual_Outputs.zip
```

| File | Description |
|---|---|
| README.md | Project documentation |
| train.py | Standalone Python implementation |
| requirements.txt | Required Python libraries |
| project3_q_learning.ipynb | Original executed notebook containing code, analysis, graphs and results |
| Project3_Actual_Outputs.zip | Original saved visualizations, displayed result tables and conclusion |

## 8. How to Run the Project

### Option A: Google Colab

1. Download `project3_q_learning.ipynb`.
2. Open the notebook in Google Colab.
3. Select a CPU runtime.
4. Run all code cells in order.

The notebook already contains the saved results from the completed experiment.

### Option B: Local Python Environment

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Run the Python script:

```bash
python train.py
```

The generated outputs will be written to:

```text
section6_outputs/
```

No external dataset is required.

## 9. Deployment, Monitoring and Maintenance

This project is a simulation-based prototype and has not been deployed in a real e-commerce platform.

For real-world implementation:

- Customer interaction data would be required.
- The trained policy could support real-time recommendation decisions.
- Customer feedback and decision outcomes should be recorded.
- Model performance should be monitored regularly.
- Retraining or alternative reinforcement learning methods could be considered if performance decreases.

## 10. Ethical Considerations and Risk Analysis

- Respect customer privacy.
- Avoid excessive or intrusive recommendations.
- Respect customer preferences and opt-out decisions.
- Avoid optimizing sales at the expense of customer experience.
- Validate the model before real-world deployment.
- Provide appropriate human oversight.

## 11. Limitations

- The experiment uses simulated experience rather than actual customer data.
- The e-commerce interpretation is conceptual.
- The model was evaluated using one training seed.
- Simulation results cannot be interpreted as actual sales or conversion improvements.
- Dependency versions may affect reproducibility.
- The standalone Python script was syntax-checked but not independently rerun during packaging.
- The archived Q-table preview contains 12 displayed rows. The complete Q-table and training history can be generated by rerunning the code.

## 12. Results Provenance

The archived plots were extracted directly from the original executed notebook.

The CSV tables preserve the results displayed during notebook execution.

No new experimental results were generated during the preparation of the GitHub submission package.

## 13. Conclusion

The project demonstrates how Tabular Q-learning can improve decision-making through repeated interaction with a simulated environment.

Compared with the random baseline, the trained agent achieved a higher average reward, increased win rate and reduced failure rate.

The results provide a conceptual foundation for risk-aware e-commerce recommendation decisions.

Further development using actual customer data, business-specific rewards and appropriate safety measures would be required before real-world implementation.
