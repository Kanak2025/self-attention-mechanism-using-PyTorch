# Minimal Transformer Attention Mechanism

## Overview

This project implements the core Self-Attention mechanism used in Transformer architectures using PyTorch.

The objective of this project is to understand how transformers process relationships between tokens using Query (Q), Key (K), and Value (V) vectors.

Instead of building a complete Transformer model, this implementation focuses on the most important component: Self-Attention.

---

## Project Structure

minimal-transformer/

├── attention.py

├── demo.py

├── README.md

├── requirements.txt

└── .gitignore

---

## Transformer Attention Flow

Input Tokens

↓

Embeddings

↓

Query (Q), Key (K), Value (V)

↓

Attention Scores (Q × Kᵀ)

↓

Softmax

↓

Attention Weights

↓

Contextual Output

---

## Self-Attention Formula

Attention(Q,K,V) = softmax((QKᵀ)/√dₖ)V

---

## Components

### Query (Q)

Represents what information a token is looking for.

### Key (K)

Represents what information a token contains.

### Value (V)

Represents the information that can be shared with other tokens.

### Attention Scores

Similarity scores are calculated between Query and Key vectors.

Higher scores indicate stronger relationships between tokens.

### Softmax

Converts similarity scores into probability distributions.

### Context Vector

A weighted combination of Value vectors based on attention weights.

---

## Example

Input Tokens:

I love AI

Example Attention Matrix:

|      | I     | love  | AI    |
| ---- | ----- | ----- | ----- |
| I    | 0.488 | 0.218 | 0.294 |
| love | 0.220 | 0.479 | 0.301 |
| AI   | 0.403 | 0.292 | 0.305 |

Interpretation:

* Token "I" attends mostly to itself.
* Token "love" attends mostly to itself.
* Token "AI" attends significantly to "I".

---

## Tensor Shapes

Input Shape:

(1, 3, 4)

Where:

* Batch Size = 1
* Sequence Length = 3
* Embedding Dimension = 4

Attention Computation:

Input → (1,3,4)

Q → (1,3,4)

K → (1,3,4)

V → (1,3,4)

Scores → (1,3,3)

Weights → (1,3,3)

Output → (1,3,4)

---

## Technologies Used

* Python
* PyTorch
* NumPy

---

## Learning Outcomes

This project helped me understand:

* Transformer architecture fundamentals
* Self-Attention mechanism
* Query, Key, and Value vectors
* Attention score computation
* Softmax probability distributions
* Tensor shapes and matrix multiplication
* Context-aware token representations

---

## Run the Project

Create a virtual environment:

python3 -m venv venv

source venv/bin/activate

Install dependencies:

pip install -r requirements.txt

Run:

python3 demo.py

---

## Future Improvements

* Multi-Head Attention
* Positional Encoding
* Transformer Encoder Block
* Attention Heatmap Visualization
* Complete Transformer Architecture
