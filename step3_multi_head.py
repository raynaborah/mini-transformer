# step3_multi_head.py
# ---------- Example usage ----------
tok2id = {"I":1, "love":2, "AI":3, "world":4, "<pad>":0}
id2tok = {v:k for k,v in tok2id.items()}

# Fake input (batch=1, seq=4)
token_ids = torch.tensor([[1,2,3,4]])   # "I love AI world"
pad_mask = build_key_padding_mask(token_ids, pad_id=0)   # shape (B,1,1,T)

# Embedding + attention
embed = nn.Embedding(len(tok2id), 16)   # d_model=16
attn_layer = MultiHeadSelfAttention(d_model=16, n_heads=4, dropout=0.1, use_causal=False)

x = embed(token_ids)   # (B,T,C)
out = attn_layer(x, key_padding_mask_add=pad_mask)   # (B,T,C)

# Inspect attention weights
with torch.no_grad():
    B,T,C = x.shape
    qkv = attn_layer.qkv(x).view(B,T,attn_layer.n_heads,3*attn_layer.head_dim)
    qkv = qkv.permute(0,2,1,3)
    q,k,v = qkv.chunk(3, dim=-1)
    scores = (q @ k.transpose(-2,-1)) / math.sqrt(attn_layer.head_dim)
    scores = scores + pad_mask
    attn = F.softmax(scores, dim=-1)  # (B,H,T,T)

# Print words + attention distribution for first head
for t in range(T):
    word = id2tok[int(token_ids[0,t])]
    attn_dist = attn[0,0,t].numpy()   # (T,) attention from token t to others
    print(f"{word:>6} attends ->", {id2tok[int(token_ids[0,i])]: round(float(attn_dist[i]),2) for i in range(T)})
