# step4_encoder_block.py
# Encoder block = LayerNorm -> Multi-Head Self-Attention -> Residual
#               + LayerNorm -> FeedForward              -> Residual
# Includes PAD masking and learned positional embeddings.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------- masks ----------
def build_key_padding_mask(token_ids, pad_id=0):
    """
    token_ids: (B, T)
    returns additive mask shaped (B,1,1,T): 0 where ok, -inf where key is PAD
    """
    NEG_INF = -1e9
    pad = (token_ids == pad_id)                 # (B, T) bool
    return pad[:, None, None, :].float() * NEG_INF  # (B,1,1,T)

# -------- Multi-Head Self-Attention ----------
class MultiHeadSelfAttention(nn.Module):
    """
    x: (B, T, C) -> (B, T, C)
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask_add=None):
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim

        qkv = self.qkv(x)                       # (B, T, 3C)
        qkv = qkv.view(B, T, H, 3 * D)          # (B, T, H, 3D)
        qkv = qkv.permute(0, 2, 1, 3)           # (B, H, T, 3D)
        q, k, v = qkv.chunk(3, dim=-1)          # each (B, H, T, D)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)  # (B, H, T, T)

        if key_padding_mask_add is not None:               # (B,1,1,T)
            scores = scores + key_padding_mask_add

        attn = F.softmax(scores, dim=-1)                   # (B, H, T, T)
        attn = self.drop(attn)

        y = attn @ v                                      # (B, H, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        y = self.out(y)                                   # (B, T, C)
        return y

# -------- Feed-Forward (position-wise MLP) ----------
class FeedForward(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x): return self.net(x)

# -------- Encoder Block (Pre-LayerNorm) ----------
class EncoderBlock(nn.Module):
    """
    Pre-LN style:
      x = x + MHA(LN(x))
      x = x + FFN(LN(x))
    """
    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, ffn_hidden, dropout)

    def forward(self, x, key_padding_mask_add=None):
        # Self-attention sublayer + residual
        x = x + self.mha(self.ln1(x), key_padding_mask_add=key_padding_mask_add)
        # Feed-forward sublayer + residual
        x = x + self.ffn(self.ln2(x))
        return x

# -------- Encoder stack with token+pos embeddings ----------
class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int,
                 ffn_hidden: int, n_layers: int, max_len: int, pad_id: int = 0, dropout: float = 0.0):
        super().__init__()
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, n_heads, ffn_hidden, dropout) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

        # Optional: zero PAD embedding so it contributes nothing directly
        with torch.no_grad():
            self.tok.weight[pad_id].zero_()

    def forward(self, token_ids):
        """
        token_ids: (B, T)
        returns:   (B, T, d_model)
        """
        B, T = token_ids.shape
        pos_ids = torch.arange(T, device=token_ids.device).unsqueeze(0).expand(B, T)  # (B, T)

        x = self.tok(token_ids) + self.pos(pos_ids)  # (B, T, C)

        # Build additive key padding mask for all layers
        kpm = build_key_padding_mask(token_ids, pad_id=self.pad_id)  # (B,1,1,T)

        for layer in self.layers:
            x = layer(x, key_padding_mask_add=kpm)

        return self.ln_f(x)

# -------- tiny demo ----------
if __name__ == "__main__":
    torch.manual_seed(0)

    # Vocab and toy sequence with PADs at the end
    vocab = ["<pad>", "red", "cat", "eat", "fish", "blue", "dog"]
    pad_id = 0
    B, T = 2, 8
    # two toy sequences, each padded to length T
    token_ids = torch.tensor([
        [1, 2, 3, 4, 0, 0, 0, 0],  # "red cat eat fish <pad> ..."
        [5, 6, 3, 1, 2, 0, 0, 0],  # "blue dog eat red cat <pad> ..."
    ])

    d_model   = 32
    n_heads   = 4
    ffn_hid   = 128
    n_layers  = 2
    max_len   = T
    dropout   = 0.1

    enc = TransformerEncoder(
        vocab_size=len(vocab),
        d_model=d_model,
        n_heads=n_heads,
        ffn_hidden=ffn_hid,
        n_layers=n_layers,
        max_len=max_len,
        pad_id=pad_id,
        dropout=dropout,
    )

    y = enc(token_ids)  # (B, T, d_model)
    print("Encoder output shape:", y.shape)
