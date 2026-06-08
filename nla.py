"""Minimal, self-contained PyTorch Natural Language Autoencoder (NLA) on CPU.

Faithful toy version of:
  "Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations"
  (Activation Verbalizer + Activation Reconstructor trained via GRPO + MSE).

Architecture:
1. ActivationVerbalizer (AV / actor):
   Injects a continuous activation vector h in R^d as a 1-token prefix embedding into a
   small causal Transformer and autoregressively samples discrete explanation tokens z.
2. ActivationReconstructor (AR / critic):
   Reads ONLY the sampled token sequence z and predicts the reconstructed vector h_hat.

Training pipeline:
- Stage 1 (Brief language grounding / SFT warmup):
  Trains AR on single-word anchors + 16/64 seed combos to ground vocabulary semantics,
  and lightly warms up AV on the 16 seed combos (analogous to starting from a pretrained LLM).
- Stage 2 (Unsupervised NLA training with GRPO):
  On 32 UNLABELED multi-attribute activations (never seen in Stage 1), AV samples groups of
  G candidate token sequences, AR evaluates reconstruction quality, and AV is trained purely
  via GRPO reconstruction reward to generalize to unseen combinations without labels.
  Evaluated on 16 held-out activations never seen in Stage 1 or Stage 2.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

COLORS = ["red", "blue", "green", "gold"]
SHAPES = ["circle", "square", "triangle", "star"]
SIZES = ["tiny", "small", "medium", "large"]

VOCAB = ["<pad>", "<bos>"] + COLORS + SHAPES + SIZES
PAD_ID = VOCAB.index("<pad>")
BOS_ID = VOCAB.index("<bos>")
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}
SEQ_LEN = 3  # "<color> <shape> <size>"


@dataclass(frozen=True)
class ActivationDataset:
    h: torch.Tensor       # (N, d_act)
    tokens: torch.Tensor  # (N, SEQ_LEN) - used for SFT seed & evaluation only
    texts: list[str]


def build_synthetic_activations(
    d_act: int = 32, seed: int = 42
) -> tuple[ActivationDataset, ActivationDataset, ActivationDataset, ActivationDataset]:
    """Build synthetic linear-representation activations for all 4x4x4 = 64 combinations."""
    g = torch.Generator().manual_seed(seed)
    concept_dirs = torch.randn(len(VOCAB), d_act, generator=g)
    concept_dirs = F.normalize(concept_dirs, dim=-1)

    single_h, single_tok, single_txt = [], [], []
    for word in COLORS + SHAPES + SIZES:
        wid = TOKEN_TO_ID[word]
        single_h.append(concept_dirs[wid])
        single_tok.append([wid, PAD_ID, PAD_ID])
        single_txt.append(word)

    all_combos = []
    for c_i, c in enumerate(COLORS):
        for s_i, s in enumerate(SHAPES):
            for sz_i, sz in enumerate(SIZES):
                ids = [TOKEN_TO_ID[c], TOKEN_TO_ID[s], TOKEN_TO_ID[sz]]
                vec = concept_dirs[ids[0]] + concept_dirs[ids[1]] + concept_dirs[ids[2]]
                vec = vec + 0.03 * torch.randn(d_act, generator=g)
                is_seed = ((c_i + s_i + sz_i) % 4 == 0)  # 16/64 Latin-balanced seed combos
                all_combos.append((vec, ids, f"{c} {s} {sz}", is_seed))

    sft_h, sft_tok, sft_txt = [], [], []
    unlabeled = []
    for vec, ids, txt, is_seed in all_combos:
        if is_seed:
            sft_h.append(vec)
            sft_tok.append(ids)
            sft_txt.append(txt)
        else:
            unlabeled.append((vec, ids, txt))

    perm = torch.randperm(len(unlabeled), generator=g).tolist()
    unlabeled = [unlabeled[i] for i in perm]

    single_ds = ActivationDataset(
        torch.stack(single_h),
        torch.tensor(single_tok, dtype=torch.long),
        single_txt,
    )
    sft_ds = ActivationDataset(
        torch.stack(sft_h),
        torch.tensor(sft_tok, dtype=torch.long),
        sft_txt,
    )
    rl_train_ds = ActivationDataset(
        torch.stack([x[0] for x in unlabeled[:32]]),
        torch.tensor([x[1] for x in unlabeled[:32]], dtype=torch.long),
        [x[2] for x in unlabeled[:32]],
    )
    eval_ds = ActivationDataset(
        torch.stack([x[0] for x in unlabeled[32:]]),
        torch.tensor([x[1] for x in unlabeled[32:]], dtype=torch.long),
        [x[2] for x in unlabeled[32:]],
    )
    return single_ds, sft_ds, rl_train_ds, eval_ds


class ActivationVerbalizer(nn.Module):
    """Injects activation h as a 1-token prefix embedding and generates token sequence z."""

    def __init__(self, d_act: int, vocab_size: int, d_model: int = 48, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.act_proj = nn.Linear(d_act, d_model)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2 + SEQ_LEN, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_logits(self, h: torch.Tensor, tokens_in: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits given injected activation h and prefix [<bos>, w_1, ...]."""
        act_tok = self.act_proj(h).unsqueeze(1)
        seq_emb = self.tok_emb(tokens_in)
        x = torch.cat([act_tok, seq_emb], dim=1)
        t = x.size(1)
        x = x + self.pos_emb[:, :t, :]
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device)
        out = self.transformer(x, mask=mask, is_causal=True)
        return self.lm_head(out[:, 1:, :])

    def sample(
        self, h: torch.Tensor, max_len: int = SEQ_LEN, greedy: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively sample content tokens z ~ pi(. | h)."""
        b = h.size(0)
        cur = torch.full((b, 1), BOS_ID, dtype=torch.long, device=h.device)
        sampled = []
        log_probs = []

        for _ in range(max_len):
            logits = self.forward_logits(h, cur)[:, -1, :]
            logits[:, PAD_ID] = -1e9
            logits[:, BOS_ID] = -1e9
            dist = torch.distributions.Categorical(logits=logits)
            tok = logits.argmax(dim=-1) if greedy else dist.sample()
            log_probs.append(dist.log_prob(tok))
            sampled.append(tok)
            cur = torch.cat([cur, tok.unsqueeze(1)], dim=1)

        return torch.stack(sampled, dim=1), torch.stack(log_probs, dim=1)

    def sequence_log_probs_and_entropy(
        self, h: torch.Tensor, target_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token log probabilities of `target_tokens` and mean token entropy."""
        bos = torch.full((h.size(0), 1), BOS_ID, dtype=torch.long, device=h.device)
        tokens_in = torch.cat([bos, target_tokens[:, :-1]], dim=1)
        logits = self.forward_logits(h, tokens_in)
        logits[:, :, PAD_ID] = -1e9
        logits[:, :, BOS_ID] = -1e9
        log_p = F.log_softmax(logits, dim=-1)
        probs = log_p.exp()
        entropy = -(probs * log_p).sum(dim=-1).mean()
        tok_log_p = log_p.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
        return tok_log_p, entropy


class ActivationReconstructor(nn.Module):
    """Maps discrete explanation tokens z back into a reconstructed activation vector h_hat."""

    def __init__(self, d_act: int, vocab_size: int, d_model: int = 32, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, d_act)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pad_mask = tokens.eq(PAD_ID)
        x = self.tok_emb(tokens)
        enc = self.encoder(x, src_key_padding_mask=pad_mask)
        # Residual connection from token embeddings keeps word composition strongly additive.
        combined = (enc + x) * (~pad_mask).float().unsqueeze(-1)
        return self.head(combined.sum(dim=1))


def decode_tokens(tok_row: torch.Tensor) -> str:
    words = [VOCAB[i] for i in tok_row.tolist() if VOCAB[i] not in ("<pad>", "<bos>")]
    return " ".join(words)


@torch.no_grad()
def evaluate_nla(av: ActivationVerbalizer, ar: ActivationReconstructor, ds: ActivationDataset) -> dict[str, float]:
    av.eval()
    ar.eval()
    z_pred, _ = av.sample(ds.h, greedy=True)
    h_hat = ar(z_pred)
    mse = F.mse_loss(h_hat, ds.h).item()
    cos = F.cosine_similarity(h_hat, ds.h, dim=-1).mean().item()
    exact_tok = (z_pred == ds.tokens).all(dim=-1).float().mean().item()
    set_matches = []
    for pred_row, true_row in zip(z_pred.tolist(), ds.tokens.tolist()):
        pred_set = {t for t in pred_row if t not in (PAD_ID, BOS_ID)}
        true_set = {t for t in true_row if t not in (PAD_ID, BOS_ID)}
        set_matches.append(len(pred_set & true_set) / max(len(true_set), 1))
    concept_acc = sum(set_matches) / len(set_matches)
    return {"mse": mse, "cos": cos, "exact_seq": exact_tok, "concept_acc": concept_acc}


def train_nla() -> None:
    torch.manual_seed(7)
    d_act = 24
    single_ds, sft_ds, rl_train_ds, eval_ds = build_synthetic_activations(d_act=d_act, seed=42)

    av = ActivationVerbalizer(d_act=d_act, vocab_size=len(VOCAB))
    ar = ActivationReconstructor(d_act=d_act, vocab_size=len(VOCAB))

    # --- Stage 1: Language grounding for AR + light SFT warmup for AV ---
    opt_av_sft = torch.optim.AdamW(av.parameters(), lr=3e-3, weight_decay=1e-2)
    opt_ar_sft = torch.optim.AdamW(ar.parameters(), lr=3e-3, weight_decay=5e-2)

    ar_h = torch.cat([single_ds.h, sft_ds.h], dim=0)
    ar_tok = torch.cat([single_ds.tokens, sft_ds.tokens], dim=0)

    for step in range(250):
        ar.train()
        h_hat = ar(ar_tok)
        loss_ar = F.mse_loss(h_hat, ar_h)
        opt_ar_sft.zero_grad()
        loss_ar.backward()
        opt_ar_sft.step()

        if step < 75:
            av.train()
            log_p, _ = av.sequence_log_probs_and_entropy(sft_ds.h, sft_ds.tokens)
            loss_av = -log_p.mean()
            opt_av_sft.zero_grad()
            loss_av.backward()
            opt_av_sft.step()

    ref_av = copy.deepcopy(av).eval()
    for p in ref_av.parameters():
        p.requires_grad_(False)

    before = evaluate_nla(av, ar, eval_ds)
    print(
        f"After SFT warmup (held-out eval) | mse={before['mse']:.4f} | "
        f"cos={before['cos']:.3f} | concept_acc={before['concept_acc']:.3f} | exact={before['exact_seq']:.3f}"
    )

    # --- Stage 2: Unsupervised GRPO on unlabeled activations ---
    opt_av_rl = torch.optim.AdamW(av.parameters(), lr=1.5e-3, weight_decay=2e-2)
    opt_ar_rl = torch.optim.AdamW(ar.parameters(), lr=1e-4, weight_decay=5e-2)

    batch_size = 16
    group_size = 12
    kl_coef = 0.002
    ent_coef = 0.005
    rl_steps = 800

    for step in range(1, rl_steps + 1):
        av.train()
        ar.train()
        idx = torch.randint(0, rl_train_ds.h.size(0), (batch_size,))
        h = rl_train_ds.h[idx]  # (B, d_act) -- ZERO labels used!

        h_rep = h.repeat_interleave(group_size, dim=0)
        with torch.no_grad():
            z_rollout, _ = av.sample(h_rep, greedy=False)
            h_hat_det = ar(z_rollout)
            # Negative L2 reconstruction error avoids cosine bias toward repeating tokens.
            rewards = -(h_hat_det - h_rep).pow(2).sum(dim=-1)

            r_grouped = rewards.view(batch_size, group_size)
            mean_r = r_grouped.mean(dim=1, keepdim=True)
            std_r = r_grouped.std(dim=1, keepdim=True).clamp_min(1e-4)
            adv = ((r_grouped - mean_r) / std_r).view(-1)

        cur_log_p, entropy = av.sequence_log_probs_and_entropy(h_rep, z_rollout)
        with torch.no_grad():
            ref_log_p, _ = ref_av.sequence_log_probs_and_entropy(h_rep, z_rollout)

        seq_log_p = cur_log_p.sum(dim=-1)
        log_ratio = (ref_log_p - cur_log_p).clamp(-10.0, 10.0)
        kl = (log_ratio.exp() - log_ratio - 1.0).sum(dim=-1).mean()
        loss_av = -(adv * seq_log_p).mean() + kl_coef * kl - ent_coef * entropy

        opt_av_rl.zero_grad()
        loss_av.backward()
        torch.nn.utils.clip_grad_norm_(av.parameters(), 1.0)
        opt_av_rl.step()

        # Keep AR anchored on grounded vocabulary definitions while adapting mildly to exact/top rollouts.
        loss_ar = F.mse_loss(ar(ar_tok), ar_h)
        opt_ar_rl.zero_grad()
        loss_ar.backward()
        torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
        opt_ar_rl.step()

        if step % 200 == 0:
            m_tr = evaluate_nla(av, ar, rl_train_ds)
            m = evaluate_nla(av, ar, eval_ds)
            print(
                f"RL step {step:4d} | rl_train cos={m_tr['cos']:.3f} acc={m_tr['concept_acc']:.3f} exact={m_tr['exact_seq']:.3f} | "
                f"held-out cos={m['cos']:.3f} acc={m['concept_acc']:.3f} exact={m['exact_seq']:.3f}"
            )

    print("\nSample held-out verbalizations (true concept vs NLA output):")
    av.eval()
    ar.eval()
    with torch.no_grad():
        z_eval, _ = av.sample(eval_ds.h[:6], greedy=True)
        h_rec = ar(z_eval)
        for i in range(6):
            cos_i = F.cosine_similarity(h_rec[i : i + 1], eval_ds.h[i : i + 1]).item()
            print(f"  true='{eval_ds.texts[i]:22s}' -> nla='{decode_tokens(z_eval[i]):22s}' (cos={cos_i:.3f})")


if __name__ == "__main__":
    train_nla()
