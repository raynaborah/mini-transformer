# step1_attention.py
import math
import torch
import torch.nn.functional as F

# --------- Core: scaled dot-product attention ----------
def scaled_dot_product_attention(q, k, v, mask=None):
    """
    q: (B, Tq, d_k)
    k: (B, Tk, d_k)
    v: (B, Tk, d_v)  usually d_v == d_k
    mask: (B, Tq, Tk) with 0s where attention is disallowed, 1s elsewhere (optional)
    """
    d_k = q.size(-1)
    # (B, Tq, Tk)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        # set disallowed positions to -inf so softmax -> 0 there
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn = F.softmax(scores, dim=-1)   # (B, Tq, Tk)
    out  = attn @ v                    # (B, Tq, d_v)
    return out, attn

# --------- helper: causal mask (no looking ahead) ----------
def causal_mask(Tq, Tk=None):
    """
    Returns a (1, Tq, Tk) lower-triangular mask with 1s allowed, 0s blocked.
    If Tk is None, assume Tk = Tq.
    """
    if Tk is None: Tk = Tq
    m = torch.ones(Tq, Tk, dtype=torch.bool)        # True = 1 = allowed
    m = torch.tril(m)                               # keep lower triangle incl. diag
    return m.unsqueeze(0)                           # (1, Tq, Tk)

if __name__ == "__main__":
    torch.manual_seed(0)

    # Tiny demo data so shapes are easy to see
    B, T, d = 1, 4, 3
    # One sequence with 4 time steps and 3 features each
    x = torch.tensor([[
        [1., 0., 1.],    # token 0
        [0., 2., 0.],    # token 1
        [1., 1., 0.],    # token 2
        [0., 0., 1.],    # token 3
    ]])  # shape (1, 4, 3)

    # For this first step: use q=k=v=x (self-attention, single head)
    q = x.clone()   # (B, T, d)
    k = x.clone()   # (B, T, d)
    v = x.clone()   # (B, T, d)

    print("=== WITHOUT MASK (each position can look at all positions) ===")
    out_free, attn_free = scaled_dot_product_attention(q, k, v, mask=None)
    print("attn matrix shape:", attn_free.shape)  # (1, 4, 4)
    print(attn_free[0].round(decimals=3))         # pretty-print the 4x4 attention

    print("\n=== WITH CAUSAL MASK (no peeking ahead) ===")
    m = causal_mask(Tq=T, Tk=T)                   # (1, 4, 4)
    out_causal, attn_causal = scaled_dot_product_attention(q, k, v, mask=m)
    print("attn matrix shape:", attn_causal.shape)
    print(attn_causal[0].round(decimals=3))
