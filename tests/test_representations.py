"""PCA stays on the training fold, and the permuted embedding is retained."""

import numpy as np
import torch

from care_trace.representations import (
    fit_clinical_encoder,
    fit_clinical_pca,
    fold_matrices,
    resolve_device,
    transform_clinical_pca,
)


REPRESENTATION = {
    "device": "cpu",
    "pca_variance": 0.9,
    "hidden": 32,
    "latent": "same_as_clinical",
    "epochs": 5,
    "batch_size": 64,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
}


def test_requested_cpu_stays_on_cpu():
    assert resolve_device("cpu").type == "cpu"


def test_pca_components_are_chosen_on_the_training_rows_only():
    rng = np.random.default_rng(0)
    train = rng.normal(loc=0.0, scale=1.0, size=(80, 3))
    test = rng.normal(loc=50.0, scale=1.0, size=(40, 3))
    scaler, pca = fit_clinical_pca(train, variance=0.9)
    assert scaler.mean_[0] < 5
    transformed = transform_clinical_pca(scaler, pca, test)
    assert transformed.shape[0] == 40
    assert transformed.shape[1] >= 1
    assert transformed.shape[1] <= 3


def test_encoder_reconstructs_its_training_columns():
    rng = np.random.default_rng(0)
    clinical = rng.normal(size=(240, 4))
    scaler, model, _loss = fit_clinical_encoder(
        clinical,
        seed=1,
        hidden=32,
        latent="same_as_clinical",
        epochs=80,
        batch_size=128,
        learning_rate=0.01,
        weight_decay=0.0,
        device=resolve_device("cpu"),
    )
    scaled = scaler.transform(clinical)
    inputs = torch.tensor(scaled, dtype=torch.float32)
    with torch.no_grad():
        reconstruction, _latent = model(inputs)
    mse = float(np.mean((reconstruction.numpy() - scaled) ** 2))
    assert mse < 0.05


def test_arm_r_keeps_a_permutation_of_the_embedding():
    rng = np.random.default_rng(1)
    demographic = rng.normal(size=(40, 2))
    clinical = rng.normal(size=(40, 3))
    train_idx = np.arange(30)
    test_idx = np.arange(30, 40)
    spec = dict(REPRESENTATION)
    spec["epochs"] = 2
    _d_train, d_test, _loss = fold_matrices(
        demographic, clinical, train_idx, test_idx, "D", seed=3, representation=spec
    )
    _r_train, r_test, _loss_r = fold_matrices(
        demographic, clinical, train_idx, test_idx, "R", seed=3, representation=spec
    )
    assert r_test.shape == d_test.shape
    assert r_test.shape[1] == demographic.shape[1] + clinical.shape[1]
    embedding_d = d_test[:, demographic.shape[1] :]
    embedding_r = r_test[:, demographic.shape[1] :]
    for column in range(embedding_d.shape[1]):
        np.testing.assert_allclose(np.sort(embedding_d[:, column]), np.sort(embedding_r[:, column]))
    assert not np.allclose(embedding_d, embedding_r)
