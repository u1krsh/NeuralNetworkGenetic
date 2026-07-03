# 🧬 Neural Network Digit Recognizer — Trained via Genetic Algorithm

A complete Python application that classifies handwritten digits (0–9) using a **neural network trained entirely with a Genetic Algorithm** — no backpropagation, no gradient descent, no ML framework training.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![NumPy](https://img.shields.io/badge/NumPy-Pure-green.svg)
![License](https://img.shields.io/badge/License-Educational-orange.svg)

---

## 📖 Overview

This project demonstrates how **evolutionary algorithms** can optimize neural network weights without computing gradients. It's designed as an educational tool for understanding:

- **Neural Network fundamentals** (forward pass, activations, loss functions)
- **Genetic Algorithms** (selection, crossover, mutation, elitism)
- **Neuroevolution** (evolving neural network weights as chromosomes)

### How It Works

```
Traditional ML:    Data → Forward Pass → Loss → Gradients → Update Weights
This Project:      Data → Forward Pass → Loss → FITNESS → Selection → Crossover → Mutation
```

Instead of computing gradients and backpropagating errors, we:
1. Create a **population** of random neural networks
2. **Evaluate** each network on a batch of training data
3. **Select** the best performers (survival of the fittest)
4. **Crossover** their weights to produce offspring
5. **Mutate** some genes for diversity
6. **Repeat** for many generations

Over time, the population evolves toward networks that classify digits correctly.

---

## 🏗️ Architecture

### Neural Network (from scratch, NumPy only)

```
Input (784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)
```

| Component | Implementation |
|---|---|
| Forward Pass | Matrix multiply + bias |
| ReLU | `max(0, x)` |
| Softmax | Numerically stable `exp(x-max)/sum` |
| Cross-Entropy Loss | `-Σ y·log(ŷ+ε)` |
| Total Parameters | 109,386 |

### Genetic Algorithm

| Operator | Methods Available |
|---|---|
| **Selection** | Tournament, Roulette Wheel |
| **Crossover** | Uniform, Single-Point, Arithmetic |
| **Mutation** | Gaussian with adaptive rate |
| **Elitism** | Top N% preserved unchanged |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
cd DigitRecognizerGA
pip install -r requirements.txt
```

### Run the Application

```bash
python main.py
```

### Quick Test (No GUI)

```bash
python main.py --test
```

---

## 🎨 GUI Features

| Feature | Description |
|---|---|
| **Drawing Canvas** | 280×280 white canvas with adjustable brush |
| **Prediction Panel** | Shows predicted digit, confidence, per-class probabilities |
| **Probability Histogram** | Bar chart of class probabilities |
| **Training Dashboard** | Live stats: generation, fitness, accuracy, mutation rate, time |
| **Live Plots** | Fitness, accuracy, and loss vs generation |
| **Hyperparameters** | All GA parameters adjustable from the GUI |
| **Model Management** | Save/Load evolved models |
| **Model Comparison** | Compare evolved vs random network |

---

## ⚙️ Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| Population Size | 50 | Number of neural networks per generation |
| Generations | 100 | Number of evolutionary cycles |
| Batch Size | 1000 | Training samples per fitness evaluation |
| Mutation Rate | 0.02 | Probability of mutating each gene |
| Crossover Rate | 0.8 | Probability of crossover vs cloning |
| Elitism | 10% | Top performers preserved unchanged |
| Adaptive Mutation | Yes | Auto-adjusts mutation based on stagnation |

---

## 📁 Project Structure

```
DigitRecognizerGA/
├── main.py                 # Entry point
├── gui.py                  # CustomTkinter GUI
├── neural_network.py       # From-scratch NN (NumPy)
├── genetic_algorithm.py    # GA engine
├── chromosome.py           # Chromosome encoding/decoding
├── population.py           # Population management
├── dataset.py              # MNIST loading
├── preprocess.py           # Canvas → MNIST preprocessing
├── visualization.py        # Live matplotlib plots
├── utils.py                # Helpers
├── weights_ga.npz          # Saved model (after training)
├── requirements.txt        # Dependencies
└── README.md               # This file
```

---

## 🔬 Mathematics

### Fitness Function

```
fitness = accuracy   (simple mode)
fitness = accuracy - λ · cross_entropy_loss   (combined mode)
```

### Chromosome Encoding

Each neural network is flattened into a 1D "chromosome":

```
chromosome = [W1.flat, b1.flat, W2.flat, b2.flat, W3.flat, b3.flat]
```

For a `[784, 128, 64, 10]` architecture: **109,386 genes** per chromosome.

### Selection (Tournament)

```
1. Randomly pick k individuals
2. Select the one with highest fitness
3. Repeat to get two parents
```

### Crossover (Uniform)

```
For each gene position i:
    child[i] = parent1[i] if random() < 0.5 else parent2[i]
```

### Mutation (Gaussian)

```
For each gene:
    if random() < mutation_rate:
        gene += N(0, mutation_scale)
```

---

## 📊 Expected Performance

| Metric | Typical Range |
|---|---|
| Training Accuracy | 80–92% |
| Test Accuracy | 75–90% |
| Training Time | 15–50 min (50 pop × 100 gen) |
| Parameters | 109,386 |

> **Note**: GA-trained networks achieve lower accuracy than gradient-based methods (~99%) but clearly demonstrate the evolutionary optimization concept.

---

## 🚫 Restrictions

This project intentionally does **NOT** use:

- ❌ Backpropagation
- ❌ Gradient Descent / SGD / Adam / RMSProp
- ❌ Automatic Differentiation
- ❌ TensorFlow/Keras/PyTorch for training
- ❌ scikit-learn neural networks

The **only** optimization method is the manually implemented Genetic Algorithm.

TensorFlow is used **solely** for downloading the MNIST dataset.

---

## 📝 License

This project is for **educational purposes** — suitable as a college AI/ML project demonstrating neuroevolution.
