"""The tabular learner functions from Lab 07."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma) -> np.ndarray:
    """Return the expected one-step lookahead for each state and action."""
    # p_next is indexed by action, state, then next state.
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(q, state, epsilon, mask, rng) -> int:
    """Explore uniformly among legal orders or choose the best legal order."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask) -> None:
    """Apply one Q-learning update in place."""
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
