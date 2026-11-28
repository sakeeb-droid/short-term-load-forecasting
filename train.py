import os
import time
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# from pytorch_forecasting.metrics import QuantileLoss
# from metrics import quantile_loss
from utils import QuantileLoss

from models import get_model


VMD_MODEL_NAMES = {
    "MFHRFNet", "VMDHRFNet", "MultiscaleVMDMixer", "VMDMixer",
    "CovariateResidualNet", "BypassOnly",
}


def _run_batch(model, batch, device):
    """Unpack one batch and run the forward pass.

    Supports two loader shapes so the same training loop works whether
    you're using WindowedVMDDataset (decomposed modes + known-future
    calendar covariates) or a plain (x, y) dataset with no VMD/future-
    covariate split:

      - len(batch) == 3 -> (x_past, x_future, y) from WindowedVMDDataset;
        x_future is passed to the model as future_covariates.
      - len(batch) == 2 -> (x, y) from a plain dataset; forward() is
        called without future_covariates.

    Which branch runs is inferred from what the loader actually yields,
    so there's no separate flag to keep in sync with the dataset choice.
    """
    if len(batch) == 3:
        x, x_future, y = batch
        x, x_future, y = x.to(device), x_future.to(device), y.to(device)
        output = model(x, future_covariates=x_future)
    else:
        x, y = batch
        x, y = x.to(device), y.to(device)
        output = model(x)
    return output, y


def train_model(
    model_type,
    train_loader,
    val_loader,
    input_size=1,
    save_dir=None,
    quantiles=[0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95],
    epochs=100,
    lr=1e-3,
    es_patience=2,
    es_min_delta=0.0,
    vmd=True,
    # ------------------------------------------------------------------
    # Architecture / optimization hyperparameters.
    # Branch options are forwarded explicitly to get_model(); optimization
    # and best-checkpoint selection remain independent of encoder choice.
    # ------------------------------------------------------------------
    hidden_size=32,
    num_layers=2,
    dropout=0.2,
    pred_len=24,
    weight_decay=0.01,
    gradient_clip_val=1.0,   # was hardcoded to 1.0; now tunable. 0 disables clipping.
    # ------------------------------------------------------------------
    # TCN/CNN architecture hyperparameters, forwarded to get_model().
    # Ignored (harmless) when model_type is GRU/BiGRU/LSTM/BiLSTM.
    # ------------------------------------------------------------------
    channels=(16, 32),
    kernel_size=3,
    n_filters=64,
    # ------------------------------------------------------------------
    # NEW: iTransformer/TSMixer/TiDE/TimeXer hyperparameters, forwarded to
    # get_model(). seq_len is required by all four (they operate over a
    # fixed lookback window); d_model/n_heads are iTransformer- and
    # TimeXer-only; decoder_output_size is TiDE-only; patch_len is
    # TimeXer-only (seq_len must be evenly divisible by it). All ignored
    # (harmless) by GRU/BiGRU/LSTM/BiLSTM/TCN/CNN.
    # ------------------------------------------------------------------
    seq_len=168,
    d_model=64,
    n_heads=4,
    decoder_output_size=16,
    patch_len=24,
    # ------------------------------------------------------------------
    # NEW: number of known-future covariate channels (e.g. calendar
    # features) -- forwarded to get_model(). 0 (default) disables the
    # future-covariates path entirely, matching old behavior. > 0 expects
    # train_loader/val_loader to yield (x_past, x_future, y) triples, e.g.
    # from WindowedVMDDataset -- see _run_batch() above.
    # ------------------------------------------------------------------
    future_size=0,
    # ------------------------------------------------------------------
    # MFHRFNet / CovariateResidualNet hyperparameters. These are forwarded
    # only when model_type selects the new model, so existing model calls
    # remain unchanged. Expected historical input order:
    # [VMD modes | optional past-only covariates | known-future history].
    # temperature_input_index=None selects the first feature after the modes.
    # ------------------------------------------------------------------
    n_modes=6,
    branch_size=16,
    temperature_input_index=None,
    load_input_index=None,
    mode_kernel_sizes=(15, 11, 7, 5, 3, 3),
    low_tcn_dilations=(1, 2, 4, 8),
    enforce_non_crossing=True,
    decoder_layers=2,
    normalize_mode_branches=False,
    use_temperature_film=False,
    use_load_bypass=True,
    quantile_increment_bias=-3.0,
    # ------------------------------------------------------------------
    # Optuna integration. Pass a trial to get pruning support.
    # ------------------------------------------------------------------
    trial=None,
    # ------------------------------------------------------------------
    # Side-effect controls, needed for unattended hyperparameter search
    # (plt.show() blocks; repeated saves under the same path collide
    # across trials since save_dir was previously ignored).
    # ------------------------------------------------------------------
    plot=True,
    save_checkpoint=True,
    verbose=True,
    condition_on_baseline=True,
    detach_baseline_conditioning=True,
    mode_encoder_types=("mlp", "tcn", "tcn", "cnn", "cnn", "linear"),
    mode_temporal_hidden_size=32,
):
    """Complete training pipeline with best-model saving and loss visualization.

    Backward compatible with the original call signature. New keyword
    arguments are additive. MFHRFNet now defaults to six independent mode
    encoders. mode_encoder_types accepts one of 'mlp', 'tcn', 'gru', 'cnn',
    or 'linear' for each mode in ascending-frequency order. For a recurrent
    comparison, use ('mlp', 'gru', 'gru', 'cnn', 'cnn', 'linear'). The legacy
    low_tcn_dilations argument controls every selected TCN branch. Rebuild
    inference models with the same branch settings; old full-model weights
    are incompatible with this redesign and require retraining.

    The best checkpoint is now written to disk the moment val_loss
    improves (not after the full loop finishes), and verbose output
    mimics tf.keras' fit()/ModelCheckpoint(verbose=1) formatting.
    """
    # --- previously `save_dir` was always overwritten here, so callers
    # could never actually control the output path. Only defaulted when
    # not explicitly provided. ---
    if save_dir is None:
        save_dir = "checkpoints_vmd" if vmd else "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    n_quantiles = len(quantiles)

    if model_type in VMD_MODEL_NAMES:
        if not vmd:
            raise ValueError(
                f"{model_type} requires VMD-decomposed inputs; set vmd=True"
            )
        if input_size < n_modes + future_size:
            raise ValueError(
                f"input_size ({input_size}) must be at least n_modes + "
                f"future_size ({n_modes + future_size}) for {model_type}"
            )
        if len(mode_kernel_sizes) != n_modes:
            raise ValueError(
                f"mode_kernel_sizes must contain {n_modes} values; "
                f"got {len(mode_kernel_sizes)}"
            )
        if n_modes != 6:
            raise ValueError(
                "The heterogeneous VMDHRFNet layout requires exactly 6 modes"
            )
        if any(k < 1 or k % 2 == 0 for k in mode_kernel_sizes):
            raise ValueError(
                "mode_kernel_sizes values must be positive and odd"
            )
        if not low_tcn_dilations or any(d < 1 for d in low_tcn_dilations):
            raise ValueError(
                "low_tcn_dilations must contain positive values"
            )
        if enforce_non_crossing and any(
            q1 >= q2 for q1, q2 in zip(quantiles, quantiles[1:])
        ):
            raise ValueError(
                "quantiles must be strictly increasing when "
                "enforce_non_crossing=True"
            )
        if enforce_non_crossing and n_quantiles % 2 == 0:
            raise ValueError(
                "VMDHRFNet's median-centred non-crossing head requires an "
                "odd number of quantiles including Q0.50"
            )
        if enforce_non_crossing and not np.isclose(
            quantiles[n_quantiles // 2], 0.5
        ):
            raise ValueError(
                "The middle quantile must be 0.50 for VMDHRFNet's "
                "median-centred non-crossing head"
            )

    model_kwargs = dict(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=pred_len,
        n_quantiles=n_quantiles,
        dropout=dropout,
        channels=channels,
        kernel_size=kernel_size,
        n_filters=n_filters,
        seq_len=seq_len,
        d_model=d_model,
        n_heads=n_heads,
        decoder_output_size=decoder_output_size,
        patch_len=patch_len,
        future_size=future_size,
    )
    if model_type in VMD_MODEL_NAMES:
        model_kwargs.update(
            n_modes=n_modes,
            branch_size=branch_size,
            temperature_input_index=temperature_input_index,
            load_input_index=load_input_index,
            mode_kernel_sizes=mode_kernel_sizes,
            low_tcn_dilations=low_tcn_dilations,
            enforce_non_crossing=enforce_non_crossing,
            decoder_layers=decoder_layers,
            normalize_mode_branches=normalize_mode_branches,
            use_temperature_film=use_temperature_film,
            use_load_bypass=use_load_bypass,
            quantile_increment_bias=quantile_increment_bias,
            condition_on_baseline=condition_on_baseline,
            detach_baseline_conditioning=detach_baseline_conditioning,
            mode_encoder_types=mode_encoder_types,
            mode_temporal_hidden_size=mode_temporal_hidden_size,
        )

    model = get_model(model_type, **model_kwargs).to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if model_type in VMD_MODEL_NAMES and model.use_mode_branches:
        expected = (n_modes, branch_size)
        if tuple(model.mode_embeddings.shape) != expected:
            raise RuntimeError(f"Expected mode_embeddings shape {expected}")
        if model.mode_encoder_types != tuple(mode_encoder_types):
            raise RuntimeError("mode_encoder_types was not forwarded correctly")

    criterion = QuantileLoss(quantiles=quantiles)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    best_model_state = None
    best_epoch = 0
    epochs_since_improvement = 0

    device = next(model.parameters()).device
    model_path = f"{save_dir}/{model_type}_best.pt" if save_checkpoint else None
    n_train_batches = len(train_loader)
    bar = "=" * 30

    for epoch in range(epochs):
        epoch_t0 = time.perf_counter()

        # ---------------- Training ----------------
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            output, y = _run_batch(model, batch, device)
            loss = criterion(y, output)
            loss.backward()
            if gradient_clip_val and gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)
            optimizer.step()
            train_loss += loss.item()

        # ---------------- Validation ----------------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                output, y = _run_batch(model, batch, device)
                loss = criterion(y, output)
                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        epoch_time = time.perf_counter() - epoch_t0
        ms_per_step = (epoch_time / n_train_batches) * 1000 if n_train_batches else 0.0

        # ---------------- tf.keras-style epoch log ----------------
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs}")
            print(
                f"{n_train_batches}/{n_train_batches} [{bar}] - {epoch_time:.0f}s "
                f"{ms_per_step:.0f}ms/step - loss: {train_loss:.4f} - val_loss: {val_loss:.4f}"
            )

        # ---------------- Optuna pruning ----------------
        if trial is not None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()

        # ---------------- Best-model tracking: save INSTANTLY on improvement ----------------
        if val_loss < best_val_loss - es_min_delta:
            prev_best = best_val_loss
            best_val_loss = val_loss
            best_epoch = epoch + 1
            # A shallow state_dict copy keeps references to tensors that
            # continue changing. Deep-copy the actual best epoch instead.
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_since_improvement = 0

            if save_checkpoint:
                torch.save(best_model_state, model_path)

            if verbose:
                if save_checkpoint:
                    print(
                        f"\nEpoch {epoch + 1:05d}: val_loss improved from {prev_best:.5f} "
                        f"to {val_loss:.5f}, saving model to {model_path}\n"
                    )
                else:
                    print(
                        f"\nEpoch {epoch + 1:05d}: val_loss improved from {prev_best:.5f} "
                        f"to {val_loss:.5f}\n"
                    )
        else:
            epochs_since_improvement += 1

        # ---------------- Early stopping (es_patience/es_min_delta) ----------------
        if es_patience is not None and epochs_since_improvement >= es_patience:
            if verbose:
                print(f"Epoch {epoch + 1}: early stopping "
                      f"(no improvement for {es_patience} epochs).\n")
            break

    # ---------------- Wrap-up ----------------
    # No save here anymore -- the best checkpoint was already written to
    # disk the moment it was found, above.
    if verbose:
        if best_model_state is not None:
            saved_note = f" (saved to {model_path})" if save_checkpoint else ""
            print(f"Training complete. Best {model_type} model: epoch {best_epoch}, "
                  f"val_loss={best_val_loss:.6f}{saved_note}")
        else:
            print("Training complete. No improvement was recorded.")

    # ---------------- Plot losses ----------------
    if plot:
        matplotlib.use("Agg")  # non-interactive: never blocks on plt.show()
        epochs_range = range(1, len(val_losses) + 1)
        best_idx = val_losses.index(min(val_losses))
        best_x = best_idx + 1
        best_y = val_losses[best_idx]

        plt.figure(figsize=(10, 6))
        plt.plot(epochs_range, train_losses, label="Train loss")
        plt.plot(epochs_range, val_losses, label="Val loss")
        plt.scatter(best_x, best_y, color="red", zorder=5, label="Best val loss")
        plt.annotate(
            f"Best: {best_y:.4f}\nEpoch {best_x}",
            xy=(best_x, best_y),
            xytext=(best_x + 0.5, best_y),
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=9,
        )
        plt.xlabel("Epoch")
        plt.ylabel("Quantile loss")
        plt.title(f"{model_type} - Training & Validation Loss")
        plt.legend()
        plt.grid(True)

        plot_path = os.path.join(save_dir, f"{model_type}_loss_plot.png")
        plt.savefig(plot_path, bbox_inches="tight")
        plt.close()

    # restore best weights into the returned model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, train_losses, val_losses, best_val_loss


if __name__ == "__main__":
    # Your input layout: [6 modes, past temperature, 8 calendar features].
    # Future covariates: 8 calendar features only (no future temperature).
    # The scaler is fitted on training data BEFORE per-context VMD; summing
    # modes reconstructs standardized load, so no extra raw-load channel.
    #
    # Default profile-informed layout (separate weights for every mode):
    #   1: global temporal MLP; 2--3: TCN; 4--5: local CNN; 6: pointwise.
    # To compare GRUs, replace BOTH the training and get_model() tuple with:
    #   ("mlp", "gru", "gru", "cnn", "cnn", "linear")
    # A no-TCN global temporal comparison uses:
    #   ("mlp", "mlp", "mlp", "cnn", "cnn", "linear")
    #
    # Use "CovariateResidualNet" for the no-mode-encoder ablation. Keep all
    # other settings the same. It ignores the branch choices computationally.
    # Old MFHRFNet checkpoints need retraining; use a separate save directory.
    # model, train_loss, val_loss, best_loss = train_model(
    #     "MFHRFNet", train_loader, val_loader,
    #     input_size=n_modes + 1 + n_exog, future_size=n_exog,
    #     n_modes=6, load_input_index=None, temperature_input_index=6,
    #     seq_len=168, pred_len=24, hidden_size=32, branch_size=8,
    #     mode_encoder_types=("mlp", "tcn", "tcn", "cnn", "cnn", "linear"),
    #     mode_temporal_hidden_size=32,
    #     low_tcn_dilations=(1, 2, 4, 8),
    #     num_layers=2, decoder_layers=2,
    #     normalize_mode_branches=False, use_temperature_film=False,
    #     use_load_bypass=True, condition_on_baseline=True,
    #     detach_baseline_conditioning=True,
    #     enforce_non_crossing=True, quantile_increment_bias=-3.0,
    #     lr=5e-4, weight_decay=0.01, dropout=0.30,
    #     epochs=200, es_patience=10,
    #     save_dir="checkpoints_mfhrf_independent_tcn",
    # )
    pass
