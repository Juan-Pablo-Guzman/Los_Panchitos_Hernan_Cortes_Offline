import numpy as np
from model import build


# =================================
# FEDAVG
# =================================

def fedavg(local_models):

    local_weights = [
        model.get_weights()
        for model in local_models
    ]

    avg_weights = [

        np.mean(weights, axis=0)

        for weights in zip(*local_weights)
    ]

    global_model = build.build_it()

    global_model.set_weights(
        avg_weights
    )

    return global_model


# =================================
# WEIGHTED FEDAVG
# =================================

def weighted_fedavg(
        local_models,
        sample_sizes
):

    total_samples = sum(sample_sizes)

    local_weights = [
        model.get_weights()
        for model in local_models
    ]

    weighted=[]

    for layer_weights in zip(*local_weights):

        layer_sum=np.zeros_like(
            layer_weights[0]
        )

        for weights,n in zip(
            layer_weights,
            sample_sizes
        ):

            layer_sum += (
                weights*(n/total_samples)
            )

        weighted.append(
            layer_sum
        )

    global_model=build.build_it()

    global_model.set_weights(
        weighted
    )

    return global_model


# =================================
# FEDPROX
# =================================

def fedprox(
        local_models,
        mu=0.01
):

    local_weights=[

        model.get_weights()

        for model in local_models
    ]

    prox_weights=[]

    for weights in zip(*local_weights):

        avg=np.mean(
            weights,
            axis=0
        )

        prox=avg*(1-mu)

        prox_weights.append(
            prox
        )

    global_model=build.build_it()

    global_model.set_weights(
        prox_weights
    )

    return global_model