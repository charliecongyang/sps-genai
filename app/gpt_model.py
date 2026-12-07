"""GPT architecture from the instructor's Module_8_Practical_GPT.ipynb (Module 9 activity)."""

import torch
from torch import nn


def causal_attention_mask(n_dest, n_src, device):
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        pos_embeddings = self.pos_emb(positions)
        token_embeddings = self.token_emb(x)
        return token_embeddings + pos_embeddings


class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        seq_len = x.size(1)

        # `allowed[i, j]` is True when query i may attend to key j.
        allowed = causal_attention_mask(seq_len, seq_len, x.device)
        # nn.MultiheadAttention wants the OPPOSITE polarity: True == "block this".
        attn_output, attn_weights = self.attn(
            x, x, x,
            attn_mask=~allowed,
            need_weights=True,
            average_attn_weights=True,   # average over heads -> (batch, seq, seq)
        )

        # sub-layer 1: attention + residual + norm
        x = self.ln_1(x + self.dropout_1(attn_output))
        # sub-layer 2: feed-forward + residual + norm
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)                     # (B, L) -> (B, L, D)
        x, attn_weights = self.transformer(x) # (B, L, D)
        logits = self.lm_head(x)              # (B, L, vocab_size)
        return logits, attn_weights
