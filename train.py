"""Standalone version of the executed Project 3 notebook.
The experiment code and settings are unchanged; notebook display is adapted for a terminal.
Run from the repository root: python src/train.py
"""
import matplotlib
matplotlib.use("Agg")
# CELL 2 — Imports
from collections import defaultdict
from pathlib import Path
import json
import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from IPython.display import display, Markdown

def display(obj):
    """Print notebook outputs in a terminal."""
    print(obj.data if isinstance(obj, Markdown) else obj.to_string(index=False) if isinstance(obj, pd.DataFrame) else obj)

# CELL 3 — Complete implementation (Section 6 / 6.1)

# 1. ENVIRONMENT SETUP
# ------------------------------------------------------------
def heading(title):
    display(Markdown('## ' + title))

heading('1. Environment setup')
ENV_NAME = 'Blackjack-v1'
OUT = Path('section6_outputs')
OUT.mkdir(exist_ok=True)

def make_env():
    # No special natural-blackjack bonus: preserve -1, 0, +1.
    return gym.make(ENV_NAME, natural=False, sab=False)

env = make_env()
n_actions = env.action_space.n
assert n_actions == 2
sample_state, _ = env.reset(seed=42)
display(pd.DataFrame({'Component': ['Environment', 'Observation space', 'Example state',
                                    'Action 0', 'Action 1', 'Rewards', 'Gymnasium version'],
                      'Value': [ENV_NAME, str(env.observation_space), str(sample_state),
                                'Stick / Stop', 'Hit / Continue', '-1, 0, +1', gym.__version__]}))

# 2. HYPERPARAMETERS
# ------------------------------------------------------------
heading('2. Hyperparameters')
SEED = 42
EPISODES = 100_000
EVAL_EPISODES = 20_000
ALPHA = 0.1
GAMMA = 1.0
EPSILON_START = 1.0
EPSILON_END = 0.05
WINDOW = 5_000
EVAL_SEED = 1_000_000

params = {'Environment': ENV_NAME, 'Gymnasium version': gym.__version__,
          'Training episodes': EPISODES, 'Evaluation episodes per policy': EVAL_EPISODES,
          'Learning rate (alpha)': ALPHA, 'Discount factor (gamma)': GAMMA,
          'Initial epsilon': EPSILON_START, 'Final epsilon': EPSILON_END,
          'Epsilon decay': 'Linear over training', 'Evaluation epsilon': 0.0,
          'Moving average window': WINDOW, 'Training seed': SEED,
          'Evaluation seed start': EVAL_SEED, 'Natural': False, 'SAB': False,
          'Policy stability checkpoint fraction': 0.8}
display(pd.DataFrame(list(params.items()), columns=['Parameter', 'Value']))
(OUT / 'configuration.json').write_text(json.dumps(params, indent=2))

# 3. Q-TABLE AND EPSILON-GREEDY ACTION SELECTION
# ------------------------------------------------------------
heading('3. Q-table and epsilon-greedy action selection')
# Unlike FrozenLake, a Blackjack observation is a tuple, not one integer.
# Each tuple indexes two Q-values: [Stick, Hit].
def initialize_q_table():
    return defaultdict(lambda: np.zeros(n_actions, dtype=float))

def epsilon_greedy_action(Q, state, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    values = Q[state]
    # Randomly break ties while training, to avoid a fixed initial preference.
    return int(rng.choice(np.flatnonzero(values == values.max())))

def greedy_action(Q, state):
    # Read-only lookup. Stick on ties or unseen states, consistently in evaluation.
    return int(np.argmax(Q.get(state, np.zeros(n_actions))))

initial_Q = initialize_q_table()
print('Example initial state:', sample_state, '| Q-values [Stick, Hit]:', initial_Q[sample_state])

# 4. TRAINING FUNCTION — TD UPDATE
# ------------------------------------------------------------
heading('4. Q-learning training function')
def update_q(Q, state, action, reward, next_state, terminated, alpha, gamma):
    # Terminal transitions have no future return. A truncation alone is not terminal.
    future_value = 0.0 if terminated else float(np.max(Q[next_state]))
    td_target = reward + gamma * future_value
    td_error = td_target - Q[state][action]
    Q[state][action] += alpha * td_error

# Small independent checks of the update rule (not experiment results).
check_Q = initialize_q_table()
s, ns = (12, 6, False), (17, 6, False)
check_Q[s][1] = 0.2
check_Q[ns][:] = [0.8, 0.1]
update_q(check_Q, s, 1, 0, ns, False, ALPHA, GAMMA)
assert np.isclose(check_Q[s][1], 0.26)
check_Q[s][1] = 0.2
update_q(check_Q, s, 1, -1, ns, True, ALPHA, GAMMA)
assert np.isclose(check_Q[s][1], 0.08)
print('TD-update checks: PASS (non-terminal and terminal).')

def sampled_policy(Q, visit_counts):
    """Snapshot of greedy decisions only where both actions were sampled."""
    return {state: greedy_action(Q, state) for state, counts in visit_counts.items()
            if np.all(counts > 0)}


def train_q_learning(env, episodes, alpha, gamma, epsilon_start, epsilon_end, seed):
    Q = initialize_q_table()
    visits = defaultdict(lambda: np.zeros(n_actions, dtype=int))
    rng = np.random.default_rng(seed)
    rewards = np.empty(episodes)
    eps_history = np.linspace(epsilon_start, epsilon_end, episodes)
    checkpoint_episode = max(1, int(0.8 * episodes))
    checkpoint_policy = {}
    for ep, epsilon in enumerate(eps_history):
        state, _ = env.reset(seed=seed if ep == 0 else None)
        done = False
        total_reward = 0.0
        while not done:
            action = epsilon_greedy_action(Q, state, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            if truncated and not terminated:
                raise RuntimeError('Unexpected truncated episode; inspect environment.')
            done = terminated or truncated
            update_q(Q, state, action, reward, next_state, terminated, alpha, gamma)
            visits[state][action] += 1
            total_reward += reward
            state = next_state
        assert total_reward in (-1, 0, 1)
        rewards[ep] = total_reward
        if ep + 1 == checkpoint_episode:
            checkpoint_policy = sampled_policy(Q, visits)
    return Q, visits, rewards, eps_history, checkpoint_episode, checkpoint_policy

# 5. ORIGINAL Q-LEARNING — TRAIN
# ------------------------------------------------------------
heading('5. Train the agent')
Q, visits, rewards, eps_history, checkpoint_episode, checkpoint_policy = train_q_learning(
    env, EPISODES, ALPHA, GAMMA, EPSILON_START, EPSILON_END, SEED)
env.close()
assert np.isfinite(np.stack(list(Q.values()))).all()
assert np.all(np.abs(np.stack(list(Q.values()))) <= 1 + 1e-10)
assert np.isclose(eps_history[0], EPSILON_START) and np.isclose(eps_history[-1], EPSILON_END)
print(f'Training complete: {len(rewards):,} episodes; {len(visits)} visited decision states.')
print(f'Final epsilon: {eps_history[-1]:.2f}; total action updates: {sum(v.sum() for v in visits.values()):,}')

# 6. LEARNING CURVES — average reward and win rate
# ------------------------------------------------------------
heading('6. Learning curves')
def moving_average(values, window):
    return np.convolve(values, np.ones(window) / window, mode='valid')

def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180, bbox_inches='tight')
    plt.close(fig)

x = np.arange(WINDOW, EPISODES + 1)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(x, moving_average(rewards, WINDOW))
ax.axhline(0, linestyle='--', linewidth=0.8)
ax.set(title='Training: average reward (5,000-episode moving average)', xlabel='Episode', ylabel='Average reward')
ax.grid(alpha=0.25)
save_plot(fig, 'learning_curve.png')

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(x, 100 * moving_average(rewards == 1, WINDOW))
ax.set(title='Training: win rate (5,000-episode moving average)', xlabel='Episode', ylabel='Win rate (%)', ylim=(0, 100))
ax.grid(alpha=0.25)
save_plot(fig, 'win_rate.png')

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(np.arange(1, EPISODES + 1), eps_history)
ax.set(title='Epsilon decay during training', xlabel='Episode', ylabel='Epsilon', ylim=(0, 1.05))
ax.grid(alpha=0.25)
save_plot(fig, 'epsilon_decay.png')

# Non-overlapping blocks for readable numeric summaries.
assert EPISODES % WINDOW == 0
blocks = rewards.reshape(-1, WINDOW)
progress = pd.DataFrame({'Episode': np.arange(WINDOW, EPISODES + 1, WINDOW),
                         'Average reward': blocks.mean(axis=1),
                         'Win rate (%)': 100 * (blocks == 1).mean(axis=1),
                         'Epsilon at block end': eps_history[WINDOW - 1::WINDOW]})
display(progress.round(4))
progress.to_csv(OUT / 'learning_progress.csv', index=False)
pd.DataFrame({'episode': np.arange(1, EPISODES+1), 'reward': rewards,
              'epsilon': eps_history}).to_csv(OUT / 'training_history.csv', index=False)
print('Training includes exploration; the learning curves are not frozen-policy test scores.')

# 7. INSPECT THE LEARNED GREEDY POLICY
# ------------------------------------------------------------
heading('7. Learned policy and Q-table')
policy_rows = []
for state, v in sorted(visits.items()):
    policy_rows.append({'player_sum': state[0], 'dealer_card': state[1], 'usable_ace': bool(state[2]),
                        'Q_stick': Q[state][0], 'Q_hit': Q[state][1],
                        'stick_visits': v[0], 'hit_visits': v[1],
                        'greedy_action': ['Stick', 'Hit'][greedy_action(Q, state)],
                        'both_actions_sampled': bool(np.all(v > 0))})
q_table = pd.DataFrame(policy_rows)
q_table.to_csv(OUT / 'q_table.csv', index=False)
display(q_table.head(12).round(4))
print('Full Q-table saved as q_table.csv. Q-values are expected returns, not win probabilities.')

# Same policy extraction as the class notebook, adapted to tuple states.
# Limit the view to player sums 12–21. Gray = one or both actions not sampled.
behaviour_rows = []
for ace in [False, True]:
    grid = np.full((10, 10), -1, dtype=int)
    for r, player in enumerate(range(12, 22)):
        for c, dealer in enumerate(range(1, 11)):
            state = (player, dealer, ace)
            if state in visits and np.all(visits[state] > 0):
                grid[r, c] = greedy_action(Q, state)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cmap = ListedColormap(['#d0d0d0', '#e4ad55', '#438ba8'])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)
    ax.imshow(grid, origin='lower', aspect='auto', cmap=cmap, norm=norm)
    ax.set_xticks(range(10), ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
    ax.set_yticks(range(10), range(12, 22))
    ax.set(title=f'Greedy policy — usable ace: {ace}', xlabel='Dealer showing card', ylabel='Player sum')
    for r in range(10):
        for c in range(10):
            ax.text(c, r, {-1: '?', 0: 'S', 1: 'H'}[grid[r, c]], ha='center', va='center', fontsize=9)
    ax.legend(handles=[Patch(color=cmap.colors[i], label=label) for i, label in
                       enumerate(['One/both actions unsampled', 'Stick', 'Hit'])],
              loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    save_plot(fig, f'policy_usable_ace_{ace}.png')
    for band, part in [('12–16', grid[:5]), ('17–21', grid[5:])]:
        known = int((part >= 0).sum())
        hits = int((part == 1).sum())
        behaviour_rows.append({'Usable ace': ace, 'Player sum band': band,
                               'States with both actions sampled': known, 'Hit states': hits,
                               'Stick states': int((part == 0).sum()),
                               'Hit share of covered states (%)': 100 * hits / known if known else np.nan})

# 8. INDEPENDENT EVALUATION — NO EXPLORATION OR Q UPDATES
# ------------------------------------------------------------
heading('8. Evaluation: random baseline vs. frozen Q-learning')
def evaluate_policy(Q, visit_counts, policy_name, episodes, seed):
    if policy_name not in ('Random', 'Q-learning (greedy)'):
        raise ValueError(f'Unknown policy: {policy_name}')
    eval_env = make_env()
    rng = np.random.default_rng(seed + 500_000)
    outcomes = np.empty(episodes)
    hit_count, actions, busts, unseen = 0, 0, 0, 0
    for ep in range(episodes):
        state, _ = eval_env.reset(seed=seed + ep)
        done, total_reward = False, 0.0
        while not done:
            if policy_name == 'Random':
                action = int(rng.integers(n_actions))
            else:
                unseen += int(state not in visit_counts)
                action = greedy_action(Q, state)
            next_state, reward, terminated, truncated, _ = eval_env.step(action)
            hit_count += int(action == 1)
            actions += 1
            # A terminal negative reward after Hit denotes a bust in this environment.
            busts += int(action == 1 and terminated and reward == -1)
            total_reward += reward
            state = next_state
            done = terminated or truncated
            if truncated and not terminated:
                raise RuntimeError('Unexpected truncated evaluation episode.')
        assert total_reward in (-1, 0, 1)
        outcomes[ep] = total_reward
    eval_env.close()
    return {'Policy': policy_name, 'Episodes': episodes, 'Average reward': outcomes.mean(),
            'Win rate (%)': 100 * (outcomes == 1).mean(), 'Loss rate (%)': 100 * (outcomes == -1).mean(),
            'Draw rate (%)': 100 * (outcomes == 0).mean(), 'Bust rate (%)': 100 * busts / episodes,
            'Hit rate (% of actions)': 100 * hit_count / actions,
            'Unseen state decisions': unseen if policy_name != 'Random' else None}

# Same independent episode seed list for both policies; action paths can diverge.
q_before = {s: v.copy() for s, v in Q.items()}
results = pd.DataFrame([evaluate_policy(Q, visits, 'Random', EVAL_EPISODES, EVAL_SEED),
                        evaluate_policy(Q, visits, 'Q-learning (greedy)', EVAL_EPISODES, EVAL_SEED)])
assert Q.keys() == q_before.keys() and all(np.array_equal(Q[s], v) for s, v in q_before.items())
assert np.allclose(results[['Win rate (%)', 'Loss rate (%)', 'Draw rate (%)']].sum(axis=1), 100)
assert np.allclose(results['Average reward'], (results['Win rate (%)'] - results['Loss rate (%)']) / 100)
print('Evaluation checks: PASS — Q-table unchanged and outcome totals consistent.')
display(results.round(4))
results.to_csv(OUT / 'evaluation.csv', index=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
results.set_index('Policy')[['Win rate (%)', 'Loss rate (%)', 'Draw rate (%)']].plot.bar(ax=ax, rot=0)
ax.set(title='Independent evaluation outcomes', ylabel='Percentage of episodes', xlabel='', ylim=(0, 100))
ax.legend(['Win', 'Loss', 'Draw'])
ax.grid(axis='y', alpha=0.2)
save_plot(fig, 'evaluation_comparison.png')

# 9. RISK AND LEARNED BEHAVIOUR — interpret the actual policy
# ------------------------------------------------------------
heading('9. Risk and qualitative behaviour')
behaviour = pd.DataFrame(behaviour_rows)
display(behaviour.round(2))
behaviour.to_csv(OUT / 'policy_behaviour.csv', index=False)
for ace in [False, True]:
    subset = behaviour[behaviour['Usable ace'] == ace]
    low, high = subset['Hit share of covered states (%)'].tolist()
    if np.isfinite(low) and np.isfinite(high):
        direction = 'less' if high < low else 'more' if high > low else 'equally'
        print(f'Usable ace={ace}: the policy is {direction} inclined to Hit across covered high-sum states '
              f'({high:.1f}%) than low-sum states ({low:.1f}%).')
    else:
        print(f'Usable ace={ace}: insufficient coverage for a low/high comparison.')
# Context-specific differences across dealer cards, rather than assuming a pattern.
covered = q_table[q_table.both_actions_sampled & q_table.player_sum.between(12, 21)]
context = covered.assign(hit=covered.greedy_action.eq('Hit')).groupby(['usable_ace', 'dealer_card'])['hit'].agg(['count', 'mean']).reset_index()
context['Hit share (%)'] = 100 * context.pop('mean')
context.to_csv(OUT / 'policy_by_dealer.csv', index=False)
print('Hit share by dealer card (covered state combinations; not action frequency):')
display(context.round(2))

# Policy stability: compare the frozen greedy decisions at 80% and 100% of training.
# Only compare states with both actions sampled at both checkpoints.
final_policy = sampled_policy(Q, visits)
common_states = sorted(checkpoint_policy.keys() & final_policy.keys())
stability_details = pd.DataFrame([
    {'player_sum': state[0], 'dealer_card': state[1], 'usable_ace': bool(state[2]),
     'checkpoint_action': ['Stick', 'Hit'][checkpoint_policy[state]],
     'final_action': ['Stick', 'Hit'][final_policy[state]],
     'same_action': checkpoint_policy[state] == final_policy[state]}
    for state in common_states],
    columns=['player_sum', 'dealer_card', 'usable_ace', 'checkpoint_action',
             'final_action', 'same_action'])
assert set(checkpoint_policy).issubset(final_policy)
stable_count = int(stability_details['same_action'].sum())
stability_pct = 100 * stable_count / len(common_states) if common_states else np.nan
stability = pd.DataFrame([{'Checkpoint episode': checkpoint_episode,
                           'Final episode': EPISODES,
                           'Checkpoint covered states': len(checkpoint_policy),
                           'Final covered states': len(final_policy),
                           'Comparable states': len(common_states),
                           'Unchanged decisions': stable_count,
                           'Changed decisions': len(common_states) - stable_count,
                           'Policy agreement (%)': stability_pct}])
print('Policy stability — within one training run, not across independent seeds:')
display(stability.round(2))
stability.to_csv(OUT / 'policy_stability.csv', index=False)
stability_details.to_csv(OUT / 'policy_stability_details.csv', index=False)
print('Agreement weights each comparable state equally. Sampling both actions does not establish confidence or optimality.')

# 10. RESULT SUMMARY AND BUSINESS REFLECTION
# ------------------------------------------------------------
heading('10. Results and conclusion')
first, last = blocks[0].mean(), blocks[-1].mean()
random_result, learned = results.iloc[0], results.iloc[1]
change = learned['Average reward'] - random_result['Average reward']
bust_change = learned['Bust rate (%)'] - random_result['Bust rate (%)']
comparison = 'higher' if change > 0 else 'lower' if change < 0 else 'equal'
summary = (f'First vs. last {WINDOW:,} training episodes: average reward {first:.4f} to {last:.4f}.\n'
           f'Greedy policy average reward {learned["Average reward"]:.4f} is {comparison} than the random baseline '
           f'({random_result["Average reward"]:.4f}); difference {change:+.4f}.\n'
           f'Greedy win/loss/draw rates: {learned["Win rate (%)"]:.2f}% / {learned["Loss rate (%)"]:.2f}% / {learned["Draw rate (%)"]:.2f}%.\n'
           f'Bust-rate difference versus random: {bust_change:+.2f} percentage points.\n'
           f'Within-run policy agreement (episode {checkpoint_episode:,} vs {EPISODES:,}): '
           f'{stability_pct:.2f}% across {len(common_states)} comparable states.\n'
           'One seed and finite simulation samples: not proof of optimality or real-world performance.\n'
           'E-commerce interpretation: select whether to continue recommendations or stop, balancing potential '
           'additional benefit against fatigue and abandonment. Risk limits and customer opt-outs would override the policy.\n'
           'The reward was not shaped; optimizing sales or clicks alone could encourage intrusive recommendations. '
           'Random exploration was confined to simulation; real business deployment requires separate data, validation and oversight.')
print(summary)
(OUT / 'conclusion.txt').write_text(summary)
print(f'\nSaved plots, tables, configuration and conclusion to {OUT.resolve()}')

