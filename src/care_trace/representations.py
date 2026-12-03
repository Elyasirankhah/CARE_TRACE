"""Fold-wise clinical representations.

Arm C replaces the clinical columns with principal components fit on the
training fold. Arm D replaces those same columns with a torch autoencoder
embedding, also fit on the training fold, and keeps the demographic
columns. Arm R permutes that embedding and keeps every permuted column.

The encoder reconstructs covariates. It does not see the treatment or the
outcome. ``device`` defaults to CPU.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

from care_trace.negative_controls import permute_columns


def resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("config requested cuda but no device is visible")
        return torch.device("cuda")
    raise ValueError(f"unknown device: {requested}")


class _Autoencoder(nn.Module):
    def __init__(self, n_in: int, hidden: int, latent: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_in),
        )

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.encoder(inputs)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(inputs)
        return self.decoder(latent), latent


def _latent_width(n_clinical: int, latent) -> int:
    if latent == "same_as_clinical":
        return n_clinical
    width = int(latent)
    if width < 1:
        raise ValueError("latent width must be at least 1")
    return width


def fit_clinical_pca(clinical_train: np.ndarray, variance: float) -> tuple[StandardScaler, PCA]:
    """Keep the fewest components that explain ``variance`` of the training fold."""
    if not 0 < variance < 1:
        raise ValueError("pca variance must lie in (0, 1)")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(np.asarray(clinical_train, dtype=float))
    pca = PCA(n_components=variance, svd_solver="full")
    pca.fit(scaled)
    return scaler, pca


def transform_clinical_pca(
    scaler: StandardScaler,
    pca: PCA,
    clinical: np.ndarray,
) -> np.ndarray:
    return pca.transform(scaler.transform(np.asarray(clinical, dtype=float)))


def fit_clinical_encoder(
    clinical_train: np.ndarray,
    seed: int,
    hidden: int,
    latent,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
) -> tuple[StandardScaler, _Autoencoder, float]:
    """Return the scaler, the encoder, and the final training reconstruction loss."""
    clinical_train = np.asarray(clinical_train, dtype=float)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clinical_train)
    n_rows, n_clinical = scaled.shape
    latent_width = _latent_width(n_clinical, latent)
    torch.manual_seed(seed)
    model = _Autoencoder(n_clinical, int(hidden), latent_width).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    data = torch.tensor(scaled, dtype=torch.float32, device=device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    batch = max(2, min(int(batch_size), n_rows))
    model.train()
    last_loss = float("nan")
    for _epoch in range(int(epochs)):
        order = torch.randperm(n_rows, generator=generator)
        for start in range(0, n_rows, batch):
            index = order[start : start + batch]
            if len(index) < 2:
                continue
            batch_x = data[index]
            reconstruction, _latent = model(batch_x)
            loss = torch.mean((reconstruction - batch_x) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach().cpu())
    model.eval()
    return scaler, model, last_loss


def transform_clinical_encoder(
    scaler: StandardScaler,
    model: _Autoencoder,
    clinical: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    scaled = scaler.transform(np.asarray(clinical, dtype=float))
    inputs = torch.tensor(scaled, dtype=torch.float32, device=device)
    with torch.no_grad():
        embedded = model.encode(inputs)
    return embedded.detach().cpu().numpy()


def fold_matrices(
    demographic: np.ndarray,
    clinical: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    arm: str,
    seed: int,
    representation: dict,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Build one fold's design matrices. The third value is an encoder training loss."""
    demographic = np.asarray(demographic, dtype=float)
    clinical = np.asarray(clinical, dtype=float)
    demo_train = demographic[train_idx]
    demo_test = demographic[test_idx]
    clinical_train = clinical[train_idx]
    clinical_test = clinical[test_idx]

    if arm == "A":
        return demo_train, demo_test, None
    if arm == "B":
        return (
            np.hstack([demo_train, clinical_train]),
            np.hstack([demo_test, clinical_test]),
            None,
        )
    if arm == "C":
        scaler, pca = fit_clinical_pca(clinical_train, float(representation["pca_variance"]))
        return (
            np.hstack([demo_train, transform_clinical_pca(scaler, pca, clinical_train)]),
            np.hstack([demo_test, transform_clinical_pca(scaler, pca, clinical_test)]),
            None,
        )
    if arm not in {"D", "R"}:
        raise ValueError(f"unknown arm: {arm}")

    device = resolve_device(str(representation["device"]))
    scaler, model, loss = fit_clinical_encoder(
        clinical_train,
        seed=seed,
        hidden=int(representation["hidden"]),
        latent=representation["latent"],
        epochs=int(representation["epochs"]),
        batch_size=int(representation["batch_size"]),
        learning_rate=float(representation["learning_rate"]),
        weight_decay=float(representation["weight_decay"]),
        device=device,
    )
    embedded_train = transform_clinical_encoder(scaler, model, clinical_train, device)
    embedded_test = transform_clinical_encoder(scaler, model, clinical_test, device)
    if arm == "R":
        embedded_train = permute_columns(embedded_train, seed + 10007)
        embedded_test = permute_columns(embedded_test, seed + 10007)
    return (
        np.hstack([demo_train, embedded_train]),
        np.hstack([demo_test, embedded_test]),
        loss,
    )
