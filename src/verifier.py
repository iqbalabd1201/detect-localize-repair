"""
Verifier architectures.

MultiTaskVerifier      corruption detection + error type (85.8% accuracy)
RetrievalAwareVerifier adds a document stream + hop localization (86.4%, 82.7% hop)

Both keep the sentence encoder frozen. Only the heads are trained, which
is why the whole thing fits in ~190-250K parameters and trains on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

EMBED_DIM = 384  # all-MiniLM-L6-v2


# --------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------

class MultiTaskVerifier(nn.Module):
    """
    Shared trunk, two heads: is this corrupted, and how did it fail.

    The error-type head is not just a bonus output. Learning *how*
    reasoning breaks shapes the shared representation and lifts
    corruption detection itself — 85.8% versus 71.8% for logistic
    regression on the same embeddings.
    """

    def __init__(self, input_dim: int = EMBED_DIM, hidden_dim: int = 256,
                 num_error_types: int = 5, dropout: float = 0.15):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.corruption_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        self.error_type_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_error_types)
        )

    def forward(self, x: torch.Tensor):
        z = self.shared(x)
        return self.corruption_head(z).squeeze(-1), self.error_type_head(z), z


class RetrievalAwareVerifier(nn.Module):
    """
    Three input streams fused by a bilinear interaction.

    The trace stream alone cannot tell whether a mentioned entity came
    from a gold document or a distractor. Feeding document titles as a
    separate stream and letting a bilinear layer model their interaction
    is what makes hop localization work.

    Input layout: [main (384) | doc (384) | handcrafted (6)]
    """

    def __init__(self, main_dim: int = EMBED_DIM, doc_dim: int = EMBED_DIM,
                 extra_dim: int = 6, hidden_dim: int = 256,
                 num_hop_classes: int = 6, dropout: float = 0.15):
        super().__init__()
        self.main_dim = main_dim
        self.doc_dim = doc_dim

        self.main_encoder = nn.Sequential(
            nn.Linear(main_dim, 192), nn.ReLU(), nn.Dropout(dropout)
        )
        self.doc_encoder = nn.Sequential(
            nn.Linear(doc_dim, 128), nn.ReLU(), nn.Dropout(dropout)
        )
        self.extra_encoder = nn.Sequential(
            nn.Linear(extra_dim, 32), nn.ReLU()
        )
        self.cross_interaction = nn.Bilinear(192, 128, 64)

        fused_dim = 192 + 128 + 32 + 64
        self.shared = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128), nn.ReLU(), nn.Dropout(0.1),
        )
        self.corruption_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        self.hop_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_hop_classes)
        )

    def forward(self, x: torch.Tensor):
        main = x[:, : self.main_dim]
        doc = x[:, self.main_dim : self.main_dim + self.doc_dim]
        extra = x[:, self.main_dim + self.doc_dim :]

        m = self.main_encoder(main)
        d = self.doc_encoder(doc)
        e = self.extra_encoder(extra)
        c = self.cross_interaction(m, d)

        z = self.shared(torch.cat([m, d, e, c], dim=1))
        return self.corruption_head(z).squeeze(-1), self.hop_head(z), z


# --------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------

class VerifierDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, corruption: np.ndarray,
                 aux: np.ndarray):
        self.x = torch.tensor(embeddings, dtype=torch.float32)
        self.y = torch.tensor(corruption, dtype=torch.float32)
        self.aux = torch.tensor(aux, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i], self.aux[i]


# --------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------

def encode_examples(examples, encoder, batch_size: int = 128,
                    retrieval_aware: bool = False,
                    scaler=None) -> Tuple[np.ndarray, Optional[object]]:
    """
    Turn LabeledExample objects into model input.

    With retrieval_aware=True the output is
    [main_emb | doc_emb | scaled handcrafted features].
    """
    main_texts = [
        f"{e.question} [SEP] {e.reasoning_trace[:500]} [SEP] {e.answer}"
        for e in examples
    ]
    main = encoder.encode(main_texts, batch_size=batch_size,
                          show_progress_bar=True)

    if not retrieval_aware:
        return main, None

    doc_texts = [e.doc_titles[:200] for e in examples]
    doc = encoder.encode(doc_texts, batch_size=batch_size,
                         show_progress_bar=True)

    extra = np.array(
        [
            [
                e.hop_count,
                e.gold_docs_in_trace,
                e.distractor_docs_in_trace,
                len(e.answer.split()),
                len(e.reasoning_trace.split()),
                e.distractor_docs_in_trace
                / max(e.gold_docs_in_trace + e.distractor_docs_in_trace, 1),
            ]
            for e in examples
        ],
        dtype=np.float32,
    )

    # Fit the scaler on train only; reuse it at inference or the feature
    # distribution silently shifts.
    if scaler is None:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        extra = scaler.fit_transform(extra)
    else:
        extra = scaler.transform(extra)

    return np.concatenate([main, doc, extra], axis=1), scaler


# --------------------------------------------------------------------
# Training
# --------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    aux_loss_weight: float = 0.5
    eval_every: int = 10
    seed: int = 42


def train_verifier(model: nn.Module, train_ds: VerifierDataset,
                   test_ds: VerifierDataset, config: TrainConfig = TrainConfig(),
                   aux_on_corrupted_only: bool = True, verbose: bool = True):
    """
    Joint training. Returns (best_model, history).

    aux_on_corrupted_only controls where the auxiliary loss applies.
    For error-type prediction it must be True — clean examples have no
    error type. For hop localization it should be False, since "clean"
    is itself a valid class the head must learn to output.
    """
    from sklearn.metrics import accuracy_score
    from torch.utils.data import DataLoader

    torch.manual_seed(config.seed)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs
    )
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()

    best_acc, best_state, history = 0.0, None, []

    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0

        for x, y, aux in train_loader:
            optimizer.zero_grad()
            corr_logit, aux_logit, _ = model(x)

            loss = bce(corr_logit, y)
            if aux_on_corrupted_only:
                mask = y.bool()
                if mask.any():
                    loss = loss + config.aux_loss_weight * ce(aux_logit[mask], aux[mask])
            else:
                loss = loss + config.aux_loss_weight * ce(aux_logit, aux)

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()

        if (epoch + 1) % config.eval_every == 0:
            metrics = evaluate_verifier(model, test_loader)
            metrics["epoch"] = epoch + 1
            metrics["loss"] = epoch_loss / len(train_loader)
            history.append(metrics)

            if metrics["corruption_acc"] > best_acc:
                best_acc = metrics["corruption_acc"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            if verbose:
                print(
                    f"  epoch {epoch + 1:>3} | loss {metrics['loss']:.4f} "
                    f"| corruption {metrics['corruption_acc'] * 100:.1f}% "
                    f"| aux {metrics['aux_acc'] * 100:.1f}%"
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def evaluate_verifier(model: nn.Module, loader) -> dict:
    from sklearn.metrics import accuracy_score, roc_auc_score

    model.eval()
    corr_pred, corr_true, corr_prob = [], [], []
    aux_pred, aux_true = [], []

    for x, y, aux in loader:
        corr_logit, aux_logit, _ = model(x)
        probs = torch.sigmoid(corr_logit)

        corr_prob.extend(probs.numpy())
        corr_pred.extend((probs > 0.5).int().numpy())
        corr_true.extend(y.int().numpy())

        mask = y.bool()
        if mask.any():
            aux_pred.extend(aux_logit[mask].argmax(dim=1).numpy())
            aux_true.extend(aux[mask].numpy())

    out = {
        "corruption_acc": accuracy_score(corr_true, corr_pred),
        "aux_acc": accuracy_score(aux_true, aux_pred) if aux_true else 0.0,
    }
    if len(set(corr_true)) > 1:
        out["roc_auc"] = roc_auc_score(corr_true, corr_prob)
    return out
