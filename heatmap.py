import torch
import matplotlib.pyplot as plt
from attention import SelfAttention

tokens = ["I", "love", "AI"]

x = torch.tensor(
    [[[1.0, 0.0, 1.0, 0.0],
      [0.0, 2.0, 0.0, 2.0],
      [1.0, 1.0, 1.0, 1.0]]]
)

attention = SelfAttention(embed_dim=4)

_, weights = attention(x)

weights = weights.detach().numpy()[0]

plt.imshow(weights)

plt.xticks(range(len(tokens)), tokens)
plt.yticks(range(len(tokens)), tokens)

plt.colorbar()

plt.title("Self Attention Heatmap")

plt.savefig("attention_heatmap.png")

plt.show()