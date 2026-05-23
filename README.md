HEAD
# Federated Learning with MNIST

## Team
(Add team members)

## Objective

Implement a federated learning workflow using the MNIST dataset and TensorFlow.

## Model

A CNN architecture was used with:

- Conv2D
- BatchNormalization
- MaxPooling
- Dropout
- Dense layers

## Local Training

The MNIST dataset was divided into six statistically equivalent subsets, simulating six clients.

Each client:

- receives global weights
- trains locally
- sends updated weights

## Aggregation Methods

### FedAvg
Traditional average of local model weights.

### Weighted FedAvg
Assigns larger influence to clients with more data.

### FedProx
Adds regularization to reduce divergence among local models.

## Results

| Method | Accuracy |
|----------|----------|
| FedAvg | 0.95+ |
| Weighted FedAvg | 0.95+ |
| FedProx | 0.95+ |

## Conclusions

Federated learning achieved competitive performance while maintaining decentralized data.

# Los_Panchitos_Hernan_Cortes_Offline
820a2a4fbf1a1a3c493375fa1a6204c19ff30d9e
