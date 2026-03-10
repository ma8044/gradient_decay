# Gradient Vanishing in RNNs: The Effect of Sequence Length

## Overview

This project investigates how the **length of input sequences affects gradient decay in recurrent neural networks (RNNs)** during backpropagation through time (BPTT). The central hypothesis is that increasing sequence length causes gradients to vanish (decay) more rapidly across timesteps, leading to degraded training dynamics and slower learning.

## Research Question

> How does the length of the input sequence affect the rate at which gradients vanish across timesteps in recurrent neural networks?

## Hypothesis

Increasing the input sequence length in an RNN language model causes gradients to decay more rapidly across timesteps, leading to earlier loss plateauing during training and reduced learning capacity for long-range dependencies.

## Methodology

### Experimental Design

**Variables:**
- **Varied:** Unroll length $T$ (number of timesteps the RNN is unrolled during training)
- **Fixed:** Dataset, model architecture, optimizer, batch size, learning rate, random seed

**Unroll Length Values Tested:** $T \in \{32, 64, 128, 256\}$

**Dataset:** WikiText-2 (raw) pre-processed as byte-level tokens

**Model:** Simple RNN language model with:
- Embedding dimension: 128
- Hidden dimension: 256
- Single RNN layer with tanh nonlinearity
- 256 output neurons (one per byte token)

### Key Techniques

#### 1. **Global Gradient Monitoring**
During training, the project tracks two gradient statistics:
- **Global gradient norm** ($\|\nabla\|$): L2 norm across all model parameters
- **Recurrent weight gradient norm** ($\|\nabla_{W_{hh}}\|$): L2 norm of gradients on recurrent connections

These metrics reveal whether gradients are exploding or vanishing during training.

#### 2. **Last-Step Loss Analysis**
To isolate gradient propagation through recurrent connections without interference from losses at intermediate timesteps:
- Compute cross-entropy loss using **only the final timestep** of the sequence
- Backpropagate once to capture how gradient signal decays backward through time
- Measure the L2 norm of gradients with respect to input embeddings at each timestep
- This reveals the "gradient profile" showing how learning signals attenuate as distance from the final timestep increases

### Procedure

For each unroll length $T$:
1. Rebuild the dataset to use sequences of length $T$
2. Train a freshly initialized RNN for 2 epochs
3. Log training loss, accuracy, and gradient norms at each step
4. Evaluate on the validation set
5. Compute gradient profiles using the last-step loss approach

## Key Findings

The notebook produces four main visualizations:

### (1) Training Loss vs Tokens Processed
Shows how quickly each model learns as a function of total tokens seen, allowing comparison of learning efficiency across different sequence lengths.

### (2) Validation Loss vs Unroll Length
Final validation performance for each $T$, indicating whether longer sequences improve or degrade generalization.

### (3) Embedding Gradient vs Distance from Last Timestep
Directly shows how gradients decay when backpropagating from a loss at the final timestep. Steeper decay curves indicate faster vanishing of gradient signals in earlier timesteps.

### (4) Recurrent Weight Gradient Norm vs Tokens Processed  
Logarithmic plot tracking the magnitude of recurrent weight gradients during training, revealing whether training becomes unstable for longer sequences.

## Dependencies

- PyTorch
- NumPy
- Matplotlib
- Hugging Face `datasets` library (for WikiText-2)

## Files

- `notebook.ipynb` - Main analysis notebook containing all code, visualizations, and results

## Results Interpretation

The hypothesis is supported if:
- **Embedding gradient profile:** Curves for larger $T$ show steeper decay (faster vanishing)
- **Recurrent gradient norms:** Smaller values or more erratic behavior for larger $T$
- **Validation loss:** Worse performance with larger $T$ suggests learning difficulty
- **Training loss:** Slower convergence or larger final loss for longer sequences

If these patterns are present, they confirm that longer sequences make it harder for gradient signals to propagate backward through time, supporting the vanishing gradient problem as a key challenge in RNN training.
