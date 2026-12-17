import numpy as np
from collections import defaultdict

from environment import select_action_with_abstention


class QLearningAgent:

    def __init__(
        self,
        alpha=0.1,
        gamma=1.0,
        epsilon=0.5,
        epsilon_min=0.05,
        epsilon_decay=0.999,
        seed=42
    ):
        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        self.q_table = defaultdict(float)
        self.visits = defaultdict(int)

    def choose_action(self, state, valid_actions):

        # Exploration
        if self.rng.random() < self.epsilon:
            return self.rng.choice(valid_actions)
        ### randomly choose and see if the values are getting  better

        # Exploitation
        q_values = [
            self.q_table[(state, a)]
            for a in valid_actions
        ]
        ### for all the actions have taken, what is the best action given current state 
        
        max_q = max(q_values)

        best_actions = [
            a for a, q in zip(valid_actions, q_values)
            if q == max_q
        ]

        return self.rng.choice(best_actions)

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        next_actions,
        done
    ):
        old_q = self.q_table[(state, action)]

        if done:
            future_q = 0.0
        else:
            future_q = max(
                self.q_table[(next_state, a)]
                for a in next_actions
            )

        target = reward + self.gamma * future_q

        self.q_table[(state, action)] = (
            old_q + self.alpha * (target - old_q)
        )

        self.visits[(state, action)] += 1

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def predict(
        self,
        env,
        entropy_threshold=0.15,
        min_visits=5
    ):
        state = env.state()

        q_values = {
            a: self.q_table.get((state, a), 0.0)
            for a in env.valid_actions()
            if self.visits.get((state, a), 0) >= min_visits
        }

        return select_action_with_abstention(
            env,
            q_values,
            entropy_threshold=entropy_threshold
        )