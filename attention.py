import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):

    def __init__(self, embed_dim):
        super().__init__()

        self.Wq = nn.Linear(embed_dim, embed_dim)
        self.Wk = nn.Linear(embed_dim, embed_dim)
        self.Wv = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        scores = scores / (K.size(-1) ** 0.5)

        attention_weights = F.softmax(
            scores,
            dim=-1
        )

        output = torch.matmul(
            attention_weights,
            V
        )

        print("\n=== Tensor Shapes ===")
        print("Input :", x.shape)
        print("Q     :", Q.shape)
        print("K     :", K.shape)
        print("V     :", V.shape)
        print("Scores:", scores.shape)
        print("Weights:", attention_weights.shape)
        print("Output:", output.shape)

        return output, attention_weights