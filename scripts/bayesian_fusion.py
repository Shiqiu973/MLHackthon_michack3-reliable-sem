### functions related to perform bayesian fusion for two probability mask
### of the segmentation from any neural-network/probability based segmentation masks
import numpy as np
from scipy.special import logit, expit
def compute_entropy(prob):
    ## small function to calculate entropy (a reflection of uncertainty) for each pixel 
    p = np.clip(prob.astype(np.float64), 1e-7, 1 - 1e-7)
    pixel_wise_entropy = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return pixel_wise_entropy


def get_metrics(prob):
    """
    Small help function to return some metrics
    """
    return {
        "entropy": compute_entropy(prob).mean(),
        "coverage": (np.abs(prob - 0.5) >= 0.4).mean(),
        "fraction": (prob >= 0.5).mean()
    }

def bayesian_update(*prob_maps, prior=0.5):
    """
    small function to consider the prior as 0.5
    and update the pixel wise probability based on two probability mask
    """
    probs = np.stack(prob_maps, axis=0)

    probs = np.clip(
        probs.astype(np.float64),
        1e-6, 1 - 1e-6
    )

    fused_logits = (
        logit(probs).sum(axis=0)
        - (len(prob_maps) - 1) * logit(prior)
    )

    return expit(fused_logits).astype(np.float32)