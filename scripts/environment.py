import numpy as np

from reliable_sem.core import Replay
from bayesian_fusion import bayesian_update, get_metrics

## vibe coding for RL environment, finished code review

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")


class SEMEnvironment:
    ## for an RL loop, we need to define
    ## (1) state space, all possible states
    ## (2) action space, all possible actions
    ## (3) reward function, 
    def __init__(
        self,
        regions,
        predictor,
        image_loader,
        prior=0.5,
        lambda_cost=3.0,
        cost_reference_s=10.0,
        entropy_bins=(0.15, 0.30),
        abstain_penalty=0.1
    ):
        self.regions = {r["roi"]: r for r in regions}

        self.predictor = predictor # dino models we have already run
        self.image_loader = image_loader

        self.prior = prior # prior probability for bayesian updates
        self.lambda_cost = lambda_cost # weight for cost 
        self.cost_reference_s = cost_reference_s 
        self.entropy_bins = entropy_bins
        self.abstain_penalty = abstain_penalty
        self.cache = {} # Cache predicted probability maps to avoid repeated DINO inference

    def reset(self, roi):
        # define a new state
        self.roi = roi
        self.replay = Replay(
            self.regions[roi],
            self.image_loader
        ) # 

        self.maps = {}
        self.done = False
        self.status = "continue"    

        self.acquire("bse_low") ## always starts with "bse_low"

        return self.state()

    def acquire(self, view):
        obs = self.replay.request(view)

        key = (self.roi, view)

        if key not in self.cache:
            self.cache[key] = self.predictor(obs.image, view)

        self.maps[view] = self.cache[key]

        self.fused_prob = bayesian_update(
            *self.maps.values(),
            prior=self.prior
        )

        self.metrics = get_metrics(self.fused_prob)

    def state(self):
        acquired = tuple(
            int(view in self.maps)
            for view in VIEWS
        ) # already acquired img views

        entropy_bin = int(
            np.digitize(
                self.metrics["entropy"],
                self.entropy_bins
            )
        )

        return acquired, entropy_bin

    def valid_actions(self, allow_abstain=False):
        if self.done:
            return []

        actions = ["accept"] + [
            view for view in VIEWS
            if view not in self.maps
        ]

        if allow_abstain:
            actions.append("abstain")

        return actions


    def step(self, action):

        if action not in self.valid_actions(allow_abstain=True):
            raise ValueError(f"Invalid action: {action}")

        if action in ("accept", "abstain"):

            self.done = True
            self.status = action

            reward = (
                -self.abstain_penalty
                if action == "abstain"
                else 0.0
            )

            return self.state(), reward, self.done

        old_entropy = self.metrics["entropy"]
        old_cost = self.replay.cost

        self.acquire(action) # 

        entropy_gain = old_entropy - self.metrics["entropy"] # calcualte the entropy gain
        cost_s = (self.replay.cost - old_cost) / 1e6

        reward = (
            entropy_gain
            - self.lambda_cost * cost_s / self.cost_reference_s
        )

        return self.state(), float(reward), self.done

def select_action_with_abstention(
    env,
    q_values,
    entropy_threshold=0.15
):

    acquisition_actions = [
        a for a in env.valid_actions()
        if a not in ("accept", "abstain")
        and a in q_values
    ]

    if acquisition_actions:

        best_action = max(
            acquisition_actions,
            key=lambda a: q_values[a]
        )

        if q_values[best_action] > 0:
            return best_action

    if env.metrics["entropy"] <= entropy_threshold:
        return "accept"

    return "abstain"