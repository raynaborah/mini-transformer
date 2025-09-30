# step5_mlm_encoder.py
# Train an Encoder (from Step 4) as a tiny BERT-style Masked Language Model (MLM).
# Self-supervised: randomly mask tokens and predict the originals.
#
# Run:
#   python step5_mlm_encoder.py

import random
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------- import your Step-4 encoder -------------
from step4_encoder_block import TransformerEncoder

device = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(1337)
torch.manual_seed(1337)

# ------------- tiny vocab -------------
# Reserve special tokens first
PAD, MASK = "<pad>", "<mask>"
WORDS = [
    "i","you","we","they","he","she",
    "red","blue","green","small","big","fast","slow",
    "cat","dog","bird","and","fish",
    "like","see","eat","chase","love"
]

VOCAB = [PAD, MASK] + WORDS
stoi = {w:i for i,w in enumerate(VOCAB)}
itos = {i:w for w,i in stoi.items()}
pad_id = stoi[PAD]
mask_id = stoi[MASK]
vocab_size = len(VOCAB)

# ------------- data helpers -------------
def sample_sentence(min_len=4, max_len=8):
    L = random.randint(min_len, max_len)
    return [random.choice(WORDS) for _ in range(L)]

def pad_to_length(ids, T, pad=pad_id):
    return ids[:T] + [pad] * max(0, T - len(ids))

def make_batch(B, T, mask_prob=0.15):
    """Return (input_ids, labels) for MLM.
       - input_ids: with some positions replaced by <mask>/random/same (80/10/10)
       - labels: -100 everywhere except the *original* id at masked positions
    """
    input_ids = []
    labels = []
    for _ in range(B):
        sent = sample_sentence()
        ids = [stoi[w] for w in sent]
        ids = pad_to_length(ids, T, pad=pad_id)

        # labels init: ignore everywhere
        lbl = [-100] * T

        # choose mask positions among NON-PAD tokens
        # we keep it simple: mask each token independently with prob=mask_prob
        for t in range(T):
            if ids[t] == pad_id:  # never mask PAD
                continue
            if random.random() < mask_prob:
                # Remember the original token in labels
                lbl[t] = ids[t]

                r = random.random()
                if r < 0.8:
                    # 80% replace with [MASK]
                    ids[t] = mask_id
                elif r < 0.9:
                    # 10% replace with random token (not special PAD)
                    rnd = random.randint(2, vocab_size-1)  # skip PAD/MASK
                    ids[t] = rnd
                else:
                    # 10% keep the same token
                    pass

        input_ids.append(ids)
        labels.append(lbl)

    input_ids = torch.tensor(input_ids, dtype=torch.long, device=device)  # (B, T)
    labels    = torch.tensor(labels,    dtype=torch.long, device=device)  # (B, T)
    return input_ids, labels

# ------------- model: encoder + MLM head -------------
class TinyMLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, ffn_hidden, n_layers, max_len, pad_id):
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            ffn_hidden=ffn_hidden,
            n_layers=n_layers,
            max_len=max_len,
            pad_id=pad_id,
            dropout=0.1,
        )
        # Simple linear head to vocab
        self.mlm_head = nn.Linear(d_model, vocab_size, bias=False)
        # (optional) Tie output weights to token embedding (classic trick)
        with torch.no_grad():
            self.mlm_head.weight.data = self.encoder.tok.weight.data

    def forward(self, input_ids):
        # Encoder outputs: (B, T, C)
        h = self.encoder(input_ids)
        logits = self.mlm_head(h)  # (B, T, V)
        return logits

# ------------- train loop -------------
def train_mlm():
    # small config so it runs on CPU
    B = 32
    T = 12                 # max sequence length
    d_model   = 96
    n_heads   = 4
    ffn_hid   = 256
    n_layers  = 2
    steps     = 800
    eval_every= 100
    lr        = 3e-4

    model = TinyMLM(vocab_size, d_model, n_heads, ffn_hid, n_layers, max_len=T, pad_id=pad_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    def batch_loss():
        inp, labels = make_batch(B, T, mask_prob=0.15)
        logits = model(inp)                         # (B, T, V)
        loss = F.cross_entropy(
            logits.view(-1, vocab_size),
            labels.view(-1),
            ignore_index=-100
        )
        return loss

    print(f"Device: {device} | Vocab: {vocab_size} | Params: ~{sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    model.train()
    for step in range(1, steps+1):
        loss = batch_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == 1:
            with torch.no_grad():
                # run a few eval batches to smooth the number
                eval_losses = []
                for _ in range(10):
                    eval_losses.append(batch_loss().item())
                print(f"step {step:4d} | train loss {loss.item():.3f} | eval loss {sum(eval_losses)/len(eval_losses):.3f}")

    return model, T

# ------------- small demo: predict a [MASK] -------------
@torch.no_grad()
def demo_predict(model, T):
    # Build a sentence, inject a MASK, and show top-5 predictions at that spot
    sent = ["we","love","small","dog","and","they","see","red","cat"]
    ids  = [stoi[w] for w in sent]
    ids  = pad_to_length(ids, T, pad=pad_id)
    # put a mask somewhere not PAD
    mask_pos = 3
    original = ids[mask_pos]
    ids[mask_pos] = mask_id

    inp = torch.tensor([ids], device=device)
    logits = model(inp)                   # (1, T, V)
    probs  = logits[0, mask_pos].softmax(-1)

    topk = torch.topk(probs, k=5)
    print("\nDemo sentence with a [MASK]:")
    shown = [itos[i] for i in ids]
    print("INPUT :", " ".join(shown))
    print("TARGET:", itos[original])
    print("TOP-5 :", [(itos[i.item()], f"{p.item():.3f}") for i,p in zip(topk.indices, topk.values)])

if __name__ == "__main__":
    model, T = train_mlm()
    demo_predict(model, T)
