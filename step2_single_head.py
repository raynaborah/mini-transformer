# step2_single_head.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- helper: causal (look-ahead) mask: lower triangle allowed ----
def causal_mask(T):
    m = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)  # True = block
    return m  # shape (T, T)

class SingleHeadSelfAttention(nn.Module):
    """
    Self-attention with a single head and learnable Q/K/V projections.
    x: (B, T, C)  -> out: (B, T, C)
    """
    def __init__(self, d_model, dropout=0.0, use_causal=False):
        super().__init__()
        self.d_model = d_model
        self.use_causal = use_causal
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        """
        x: (B, T, C)
        key_padding_mask: (B, T) bool, True where tokens are PAD (to be ignored)
        """
        B, T, C = x.shape

        # 1) project to Q,K,V (still single head, so dims stay C)
        q = self.q_proj(x)  # (B, T, C)
        k = self.k_proj(x)  # (B, T, C)
        v = self.v_proj(x)  # (B, T, C)

        # 2) scaled dot-product scores
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(C)  # (B, T, T)

        # 3) apply masks BEFORE softmax
        if key_padding_mask is not None:
            # block columns (keys) that are PAD everywhere
            scores = scores.masked_fill(key_padding_mask[:, None, :], float("-inf"))
        if self.use_causal:
            cm = causal_mask(T).to(x.device)               # (T, T) True where blocked
            scores = scores.masked_fill(cm, float("-inf")) # broadcast over batch

        # 4) attention weights
        attn = F.softmax(scores, dim=-1)   # (B, T, T)
        attn = self.drop(attn)

        # 5) weighted sum of values + output projection
        out = attn @ v                     # (B, T, C)
        out = self.o_proj(out)             # (B, T, C)
        return out, attn

# ------------------ demo ------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    # tiny vocab with 4 words; 3-dim embeddings to match Step 1
    words = ["red","cat","eat","fish"]
    ids = torch.tensor([[0,1,2,3]])  # (B=1, T=4)

    d_model = 3
    emb = nn.Embedding(len(words), d_model)
    with torch.no_grad():
        emb.weight.copy_(torch.tensor([
            [1.,0.,1.],  # "red"
            [0.,2.,0.],  # "cat"
            [1.,1.,0.],  # "eat"
            [0.,0.,1.],  # "fish"
        ]))

    x = emb(ids)  # (1,4,3)

    # No padding in this simple demo
    pad_mask = None

    print("=== Single-head self-attention (no causal mask) ===")
    attn_layer = SingleHeadSelfAttention(d_model=d_model, dropout=0.0, use_causal=False)
    out_free, A_free = attn_layer(x, key_padding_mask=pad_mask)
    print("attention shape:", A_free.shape)      # (1, 4, 4)
    print(A_free[0].round(decimals=3))

    print("\n=== Single-head self-attention (with causal mask) ===")
    attn_causal = SingleHeadSelfAttention(d_model=d_model, dropout=0.0, use_causal=True)
    out_causal, A_causal = attn_causal(x, key_padding_mask=pad_mask)
    print("attention shape:", A_causal.shape)    # (1, 4, 4)
    print(A_causal[0].round(decimals=3))
