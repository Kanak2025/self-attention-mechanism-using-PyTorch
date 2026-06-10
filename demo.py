import torch
from attention import SelfAttention

tokens = ["I", "love", "AI"]

x = torch.tensor(
    [[[1.0, 0.0, 1.0, 0.0],
      [0.0, 2.0, 0.0, 2.0],
      [1.0, 1.0, 1.0, 1.0]]]
)

attention = SelfAttention(embed_dim=4)

output, weights = attention(x)

# Remove batch dimension
weights = weights[0]

print("\nTokens:")
print(tokens)

print("\nAttention Matrix\n")

print(f"{'':<10}", end="")

for token in tokens:
    print(f"{token:<10}", end="")

print()

for i, row in enumerate(weights):
    print(f"{tokens[i]:<10}", end="")

    for value in row:
        print(f"{value.item():<10.3f}", end="")

    print()

print("\nOutput:")
print(output)