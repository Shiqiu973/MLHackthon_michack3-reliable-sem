import os
import torch
import numpy as np

from segmentation_full_image import load_model, predict, backbone_load
import torch
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")


def load_predictor(fold, MODEL_ROOT, backbone=None):

    if backbone is None:
        backbone = backbone_load()

    backbone.eval().requires_grad_(False)

    models = {}

    for view in VIEWS:
        path = os.path.join(
            MODEL_ROOT, "dino", view, f"fold_{fold}", "best.pt"
        )

        model, size = load_model(path, backbone=backbone)
        model.eval().requires_grad_(False)

        models[view] = (model, size)

    def predictor(image, view):
        model, size = models[view]
        _, prob, _ = predict(model, image, size)
        return np.asarray(prob, dtype=np.float32)

    return predictor