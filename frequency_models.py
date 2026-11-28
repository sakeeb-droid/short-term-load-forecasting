"""Frequency forecasting models with the ACTUAL upstream VMDNet implementation.

Models
------
VMDNet                Adapter around the authors' unchanged point-model modules.
VMDNetQuantile        Actual upstream backbone + our exogenous quantile readout.
AdditiveQuantileNet   Our independent mode forecasts -> SUM -> quantile readout.
MFHRFNet              Previous mode-feature fusion architecture (unchanged).
CovariateResidualNet  Previous historical/future-covariate ablation (unchanged).

Upstream dependency and publication fidelity
-------------------------------------------
Repository: https://github.com/weibin-feng/VMDNet
Verified revision: d72ba5c0d8b6d61a7e03300d396b33b42b22d914
Paper: https://arxiv.org/abs/2509.15394

The earlier approximate VMDNet classes have been replaced. We import actual
models/VMDNet.py and utils/vmd_utils.py from a local checkout, verify their
contents, and execute the original decomposition, embedding, decoder and fusion.
No upstream source is embedded here. Upstream dependencies: PyTorch, Python math.
The model calls are tested against the original VMDNet.forward for equal CPU
outputs given identical weights, input load and time features. This does not
reproduce a published benchmark score or perform the paper's K/alpha search.

One-time setup (run in your project directory):
    git clone https://github.com/weibin-feng/VMDNet.git VMDNet
    git -C VMDNet checkout d72ba5c0d8b6d61a7e03300d396b33b42b22d914

Pass upstream_repo='./VMDNet', or set the VMDNET_REPO environment variable.
Your utils.py/models.py are not shadowed: upstream imports use a private
namespace. Nothing is downloaded automatically during model construction.
No checkout is required for our three discussed models.

Input modes and time features
-----------------------------
Your standard input is (B,168,15): [6 modes, temperature, 8 calendar features].
Future input is (B,24,8): calendar ONLY, no future temperature.

VMDNet input_layout='raw' (explicit option): first column is standardized raw load.
VMDNetQuantile input_layout='modes' (default): first K columns are additive modes.
decomposition='upstream' (explicit reference option): the official VMD is applied to input load.
For mode inputs, load is reconstructed by summation first. This reruns VMD; it
uses the authors' real omega values and ordering, not a spectral estimate.
Your modes must retain a common additive scale, as with scaling BEFORE VMD.

Both models now default to your decomposition: decomposition='precomputed',
input_layout='modes', and supply center_frequencies=(B,K). These must be actual
VMD centre frequencies in cycles/sample, aligned with the input modes. This
keeps the original neural modules but uses your external preprocessing; report
that distinction. Both decomposition routes use historical observations only.

The official hourly temporal embedding needs exactly FOUR historical features.
Supply time_features=(B,L,4), or select time_feature_indices=(i,j,k,l) from x.
Using your hour/day sine/cosine columns is supported but changes the time
encoding from the authors' original timeF representation: document the choice.
No zero/fabricated time features or guessed frequency inputs are substituted.

Quick start with your EXISTING loaders (explicit calendar encoding adaptation)
-----------------------------------------------------------------------------
    from frequency_models import get_model, train_frequency_model
    model = get_model(
        'VMDNetQuantile', upstream_repo='./VMDNet',
        input_size=15, future_size=8, seq_len=168, output_size=24,
        hidden_size=32, num_layers=2, dropout=0.30,
        input_layout='modes', decomposition='precomputed',
        time_feature_indices=(7,8,9,10),  # select your actual four calendar columns
        vmd_alpha=2000., vmd_tau=0., vmd_tol=1e-7,
    )
    vmd_train = make_vmdnet_loader(train_loader)
    vmd_val = make_vmdnet_loader(val_loader)
    model, train_loss, val_loss, best_loss = train_frequency_model(
        model, vmd_train, vmd_val, lr=1e-4, epochs=200,
        es_patience=12, scheduler_patience=3,
        checkpoint_path='checkpoints/VMDNetQuantile_best.pt',
    )

For a native point-reference input, explicitly set input_size=1,
input_layout='raw', decomposition='upstream' and use
model(raw_load, time_features=historical_time_features). Dictionary batches:
    {'x': raw_load, 'y': target, 'time_features': historical_time_features}
For precomputed modes, add 'center_frequencies'; for the quantile adapter add
'future_covariates'. Existing (x,y) and (x,future,y) batches are also supported
when time_feature_indices supplies the required historical time inputs.

Our new additive model:
    model = get_model(
        'AdditiveQuantileNet', input_size=15, future_size=8,
        seq_len=168, output_size=24, hidden_size=32, branch_size=8,
        dropout=0.30, covariate_integration='both',
        mode_encoder_types=('mlp','tcn','tcn','cnn','cnn','linear'),
    )
Its summed point trajectory replaces the raw-load bypass. A small readout adds
median/interval corrections. No per-mode labels or auxiliary point loss are
introduced: components are aggregate-QL-trained contributions, not guaranteed
physical-mode continuations. Do not sum mode quantiles or inverse-transform
individual components using the aggregate load's scaler mean.

VMDNet emits (B,H,1); quantile models emit (B,H,Q). forward_components() exposes
point_forecast, components and, for the quantile adaptations, quantiles and
quantile_correction. VMDNet also exposes historical_modes and real centres.

Trainer/checkpoints
-------------------
The included trainer takes a MODEL INSTANCE. It uses point MSE for VMDNet and
ONLY equally weighted aggregate QL for the quantile models. It preserves the
copy.deepcopy best state, target-count-weighted epoch losses and the revised
plateau scheduler. No seed/determinism settings are imposed. It returns your
usual four results; training_history also records learning rates.

get_model-created checkpoints include constructor options and upstream revision.
    model = load_frequency_checkpoint(path, upstream_repo='./VMDNet')
The override supports moving a checkpoint to another machine. Our existing
models can still load version-1 checkpoint bundles. Earlier APPROXIMATE VMDNet
checkpoints are intentionally rejected and require retraining.

Existing models.py/train.py are not modified. The old trainer does not recognize
these new model names; use train_frequency_model supplied here. Run this file
with --upstream-repo ./VMDNet for a small CPU shape demonstration of all models,
or without arguments to demonstrate only the three dependency-free models.
"""
from __future__ import annotations

import copy
import builtins
import hashlib
import importlib.util
import os
import sys
import threading
from types import SimpleNamespace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# Previously discussed models and their helpers, preserved from models.py.
class _TemporalMLPModeEncoder(nn.Module):
    """Global temporal mixing with an unnormalized residual amplitude path.

    Each latent channel mixes the entire historical context through the same
    bottleneck MLP. All historical positions are retained for later fusion.
    """

    def __init__(self, seq_len, hidden_size, temporal_hidden_size, dropout):
        super().__init__()
        self.input_projection = nn.Linear(1, hidden_size)
        self.temporal_mlp = nn.Sequential(
            nn.Linear(seq_len, temporal_hidden_size), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(temporal_hidden_size, seq_len),
            nn.Dropout(dropout),
        )
        self.feature_mlp = nn.Sequential(
            nn.Linear(hidden_size, 2 * hidden_size), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * hidden_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, mode):
        z = self.input_projection(mode)
        z = z + self.temporal_mlp(z.transpose(1, 2)).transpose(1, 2)
        return z + self.feature_mlp(z)


class _ResidualModeTCNBlock(nn.Module):
    """Two causal temporal convolutions per residual block, with dilation d."""

    def __init__(self, hidden_size, dilation, dropout):
        super().__init__()
        self.left_padding = 2 * dilation  # kernel size is three
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden_size, hidden_size, 3, dilation=dilation,
                          groups=hidden_size),
                nn.Conv1d(hidden_size, hidden_size, 1),
                nn.GELU(), nn.Dropout(dropout),
            )
            for _ in range(2)
        ])

    def forward(self, x):
        z = x
        for conv in self.convs:
            z = conv(F.pad(z, (self.left_padding, 0)))
        return x + z


class _PeriodicModeTCNEncoder(nn.Module):
    """Sequence-preserving TCN; (1, 2, 4, 8) gives a 61-step receptive field."""

    def __init__(self, hidden_size, dilations, dropout):
        super().__init__()
        self.receptive_field = 1 + 4 * sum(dilations)
        self.input_projection = nn.Conv1d(1, hidden_size, 1)
        self.blocks = nn.ModuleList([
            _ResidualModeTCNBlock(hidden_size, d, dropout) for d in dilations
        ])

    def forward(self, mode):
        z = self.input_projection(mode.transpose(1, 2))
        for block in self.blocks:
            z = block(z)
        return z.transpose(1, 2)


class _GRUModeEncoder(nn.Module):
    """Single-layer recurrent alternative retaining every historical state."""

    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.gru = nn.GRU(1, hidden_size, batch_first=True)
        self.residual_projection = nn.Linear(1, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, mode):
        z, _ = self.gru(mode)
        return self.residual_projection(mode) + self.dropout(z)


class _LocalModeCNNEncoder(nn.Module):
    """Small residual CNN with nonlinear parallel paths before merging.

    Symmetric padding uses only positions in the observed context; it does
    not consume forecast targets. No pooling or temporal downsampling.
    """

    def __init__(self, hidden_size, kernel_size, dropout):
        super().__init__()
        kernels = sorted({3, kernel_size})
        self.residual_projection = nn.Conv1d(1, hidden_size, 1)
        self.paths = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, hidden_size, k, padding=k // 2),
                nn.GELU(), nn.Dropout(dropout),
            )
            for k in kernels
        ])
        self.merge = nn.Sequential(
            nn.Conv1d(len(kernels) * hidden_size, hidden_size, 1),
            nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, mode):
        x = mode.transpose(1, 2)
        z = self.merge(torch.cat([path(x) for path in self.paths], dim=1))
        return (self.residual_projection(x) + z).transpose(1, 2)


class _LinearModeEncoder(nn.Module):
    """Minimal encoder for the highest-frequency/noise-like VMD mode."""

    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, mode):
        return self.projection(mode)


class _MixerBlock(nn.Module):
    """TSMixer-style residual time mixing followed by feature mixing."""

    def __init__(self, sequence_length, feature_size, ff_size, dropout):
        super().__init__()
        self.temporal_norm = nn.LayerNorm(sequence_length)
        self.temporal_mlp = nn.Sequential(
            nn.Linear(sequence_length, ff_size), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_size, sequence_length), nn.Dropout(dropout),
        )
        self.feature_norm = nn.LayerNorm(feature_size)
        self.feature_mlp = nn.Sequential(
            nn.Linear(feature_size, ff_size), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_size, feature_size), nn.Dropout(dropout),
        )

    def forward(self, x):
        time_view = x.transpose(1, 2)
        time_view = time_view + self.temporal_mlp(self.temporal_norm(time_view))
        x = time_view.transpose(1, 2)
        return x + self.feature_mlp(self.feature_norm(x))


class _ResidualMLP(nn.Module):
    """TiDE-style dense residual block operating independently per horizon."""

    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(self.norm(x))


class _NonCrossingQuantileHead(nn.Module):
    """Median-centred ordered quantiles with separate lower/upper widths."""

    def __init__(self, hidden_size, n_quantiles, increment_bias=-3.0):
        super().__init__()
        if n_quantiles < 1 or n_quantiles % 2 == 0:
            raise ValueError(
                "The median-centred non-crossing head requires an odd, "
                "positive n_quantiles"
            )
        self.n_side = n_quantiles // 2
        self.median = nn.Linear(hidden_size, 1)
        self.lower_steps = (
            nn.Linear(hidden_size, self.n_side) if self.n_side else None
        )
        self.upper_steps = (
            nn.Linear(hidden_size, self.n_side) if self.n_side else None
        )
        for layer in (self.lower_steps, self.upper_steps):
            if layer is not None:
                nn.init.normal_(layer.weight, mean=0.0, std=1e-3)
                nn.init.constant_(layer.bias, increment_bias)

    def forward(self, x):
        median = self.median(x)
        if self.n_side == 0:
            return median
        lower_distance = (
            F.softplus(self.lower_steps(x)) + 1e-6
        ).cumsum(dim=-1)
        upper_distance = (
            F.softplus(self.upper_steps(x)) + 1e-6
        ).cumsum(dim=-1)
        lower = (median - lower_distance).flip(dims=(-1,))
        upper = median + upper_distance
        return torch.cat([lower, median, upper], dim=-1)


class MFHRFNet(nn.Module):
    """Multi-frequency heterogeneous residual fusion forecasting network.

    Interface (matching the other models in this file):
      x: (batch, seq_len, input_size)
      future_covariates: (batch, pred_len, future_size), optional
      output: (batch, pred_len, n_quantiles)

    Expected channel order is:
      [VMD modes | optional past-only covariates | known-future history]

    The first ``n_modes`` channels are VMD modes. The final ``future_size``
    channels of ``x`` must be the historical slice of ``future_covariates`` in
    the same order. ``temperature_input_index`` is temperature's absolute
    position in ``x``. By default it is the first channel after the VMD modes,
    so temperature may be either past-only or part of the known-future block.
    ``load_input_index`` may identify a separately scaled aggregate-load
    channel for the adaptive persistence-residual pathway. When it is ``None``,
    the aggregate is reconstructed by summing the VMD modes; this fallback is
    valid only when all modes retain a common additive scale.

    The six modes must be ordered from low to high center frequency. Default
    independent branches: Mode 1 global temporal MLP; Modes 2--3 residual TCNs;
    Modes 4--5 local residual CNNs; Mode 6 minimal pointwise projection.
    mode_encoder_types selects 'mlp', 'tcn', 'gru', 'cnn', or 'linear' per mode.
    Matching types never share weights. All branches retain (batch, seq_len,
    branch_size). This layout follows the observed mode profiles, not an
    assumption that frequency rank guarantees a fixed period across samples.
    Existing full-model checkpoints require retraining after this redesign.

    Mode amplitudes are preserved by default. The aggregate-load pathway is
    initialized as previous-day persistence and remains trainable. It is added
    at the output and, by default, supplied as a detached decoder condition.
    Set condition_on_baseline=False for output-only addition. The branches
    and future-aware decoder learn quantile-specific residuals. Per-mode
    quantiles are not added because quantiles are not generally additive.
    """

    def __init__(
        self,
        input_size,
        seq_len=168,
        pred_len=24,
        n_modes=6,
        branch_size=16,
        hidden_size=64,
        num_layers=2,
        n_quantiles=7,
        dropout=0.2,
        future_size=0,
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
        use_mode_branches=True,
        condition_on_baseline=True,
        detach_baseline_conditioning=True,
        mode_encoder_types=("mlp", "tcn", "tcn", "cnn", "cnn", "linear"),
        mode_temporal_hidden_size=32,
    ):
        super().__init__()
        if seq_len < 1 or pred_len < 1:
            raise ValueError("seq_len and pred_len must be positive")
        if n_modes != 6:
            raise ValueError(
                "The heterogeneous VMDHRFNet layout requires exactly 6 modes"
            )
        if decoder_layers < 1:
            raise ValueError("decoder_layers must be at least 1")
        if input_size < n_modes + future_size:
            raise ValueError(
                f"input_size ({input_size}) must be at least n_modes + "
                f"future_size ({n_modes + future_size})"
            )
        if len(mode_kernel_sizes) != n_modes:
            raise ValueError(
                f"mode_kernel_sizes needs {n_modes} values; "
                f"got {len(mode_kernel_sizes)}"
            )
        if any(k < 1 or k % 2 == 0 for k in mode_kernel_sizes):
            raise ValueError("mode_kernel_sizes values must be positive and odd")
        if not low_tcn_dilations or any(d < 1 for d in low_tcn_dilations):
            raise ValueError("low_tcn_dilations must contain positive values")
        if branch_size < 1 or mode_temporal_hidden_size < 1:
            raise ValueError("branch_size and mode_temporal_hidden_size must be positive")
        if isinstance(mode_encoder_types, str) or len(mode_encoder_types) != n_modes:
            raise ValueError("mode_encoder_types must contain exactly six encoder names")
        allowed_encoders = {"mlp", "tcn", "gru", "cnn", "linear"}
        if any(name not in allowed_encoders for name in mode_encoder_types):
            raise ValueError(
                "mode_encoder_types entries must be mlp, tcn, gru, cnn, or linear"
            )
        if temperature_input_index is None and input_size > n_modes:
            temperature_input_index = n_modes
        if temperature_input_index is not None and not (
            n_modes <= temperature_input_index < input_size
        ):
            raise ValueError(
                "temperature_input_index must identify a non-mode channel in "
                f"x [{n_modes}, {input_size - 1}]"
            )
        if load_input_index is not None and not (
            n_modes <= load_input_index < input_size
        ):
            raise ValueError(
                "load_input_index must identify a non-mode channel in "
                f"x [{n_modes}, {input_size - 1}]"
            )
        if (
            load_input_index is not None
            and load_input_index == temperature_input_index
        ):
            raise ValueError(
                "load_input_index and temperature_input_index must identify "
                "different channels"
            )

        self.input_size = input_size
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_modes = n_modes
        self.future_size = future_size
        self.temperature_input_index = temperature_input_index
        self.load_input_index = load_input_index
        self.use_temperature_film = use_temperature_film
        self.use_load_bypass = use_load_bypass
        self.use_mode_branches = use_mode_branches
        self.condition_on_baseline = condition_on_baseline
        self.detach_baseline_conditioning = detach_baseline_conditioning
        self.mode_encoder_types = tuple(mode_encoder_types)
        self.mode_temporal_hidden_size = mode_temporal_hidden_size

        # Independent weights prevent the trend and daily modes from being
        # forced through one shared encoder. The old low_tcn_dilations name is
        # retained for API compatibility; it now controls every 'tcn' branch.
        # mode_kernel_sizes[i] controls a 'cnn' branch at index i only.
        if use_mode_branches:
            self.mode_encoders = nn.ModuleList()
            for i, encoder_type in enumerate(self.mode_encoder_types):
                if encoder_type == "mlp":
                    encoder = _TemporalMLPModeEncoder(
                        seq_len, branch_size, mode_temporal_hidden_size, dropout
                    )
                elif encoder_type == "tcn":
                    encoder = _PeriodicModeTCNEncoder(
                        branch_size, tuple(low_tcn_dilations), dropout
                    )
                elif encoder_type == "gru":
                    encoder = _GRUModeEncoder(branch_size, dropout)
                elif encoder_type == "cnn":
                    encoder = _LocalModeCNNEncoder(
                        branch_size, mode_kernel_sizes[i], dropout
                    )
                else:
                    encoder = _LinearModeEncoder(branch_size, dropout)
                self.mode_encoders.append(encoder)
            self.mode_embeddings = nn.Parameter(torch.empty(n_modes, branch_size))
            nn.init.normal_(self.mode_embeddings, mean=0.0, std=0.02)
            self.mode_output_norms = nn.ModuleList([
                nn.LayerNorm(branch_size)
                if normalize_mode_branches else nn.Identity()
                for _ in range(n_modes)
            ])

        self.temperature_encoder = None
        self.temperature_film = None
        if temperature_input_index is not None:
            self.temperature_encoder = nn.Sequential(
                nn.Linear(1, branch_size), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(branch_size, branch_size),
            )
            if use_temperature_film and use_mode_branches:
                # Optional ablation: learned temperature scale and shift for
                # every mode. Disabled by default to reduce over-specializing.
                self.temperature_film = nn.Linear(
                    branch_size, 2 * n_modes * branch_size
                )

        excluded_covariates = {
            i for i in (temperature_input_index, load_input_index)
            if i is not None
        }
        self.other_covariate_indices = [
            i for i in range(n_modes, input_size)
            if i not in excluded_covariates
        ]
        calendar_size = len(self.other_covariate_indices)
        self.calendar_encoder = None
        if calendar_size > 0:
            self.calendar_encoder = nn.Sequential(
                nn.Linear(calendar_size, branch_size), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(branch_size, branch_size),
            )

        stacked_size = n_modes * branch_size if use_mode_branches else 0
        stacked_size += branch_size if self.temperature_encoder is not None else 0
        stacked_size += branch_size if self.calendar_encoder is not None else 0
        if stacked_size == 0:
            raise ValueError("CovariateResidualNet requires historical covariates")
        self.history_projection = nn.Sequential(
            nn.Linear(stacked_size, hidden_size), nn.GELU(), nn.Dropout(dropout)
        )
        self.history_mixers = nn.ModuleList([
            _MixerBlock(seq_len, hidden_size, hidden_size * 2, dropout)
            for _ in range(num_layers)
        ])
        self.history_to_horizon = nn.Linear(seq_len, pred_len)

        # Adaptive persistence-residual pathway. Prefer an explicit aggregate-
        # load channel via load_input_index when the VMD modes were scaled
        # independently; summing modes is valid only on a common additive scale.
        self.load_to_horizon = None
        if use_load_bypass:
            self.load_to_horizon = nn.Linear(seq_len, pred_len)
            with torch.no_grad():
                self.load_to_horizon.weight.zero_()
                self.load_to_horizon.bias.zero_()
                if seq_len >= pred_len:
                    # Initialize as previous-day persistence; training remains
                    # free to adapt every coefficient afterward.
                    start = seq_len - pred_len
                    for h in range(pred_len):
                        self.load_to_horizon.weight[h, start + h] = 1.0

        self.future_encoder = None
        self.future_mixers = nn.ModuleList()
        if future_size > 0:
            self.future_encoder = nn.Sequential(
                nn.Linear(future_size, hidden_size), nn.GELU(), nn.Dropout(dropout)
            )
            self.future_mixers = nn.ModuleList([
                _MixerBlock(pred_len, hidden_size, hidden_size * 2, dropout)
                for _ in range(max(1, num_layers // 2))
            ])

        # TiDE-style horizon decoder. Known-future covariates are included
        # twice: once as a learned representation and once through a direct
        # raw bypass so exact calendar indicators cannot be washed out.
        decoder_input_size = hidden_size
        if future_size > 0:
            decoder_input_size += hidden_size + future_size
        # Original unconditional concatenation retained as commented reference.
        # One flag now controls both the decoder width and baseline input.
        # if use_load_bypass:
        #     decoder_input_size += 1
        if use_load_bypass and condition_on_baseline:
            decoder_input_size += 1
        self.decoder_projection = nn.Sequential(
            nn.Linear(decoder_input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.decoder_blocks = nn.ModuleList([
            _ResidualMLP(hidden_size, dropout)
            for _ in range(decoder_layers)
        ])

        self.output_norm = nn.LayerNorm(hidden_size)
        self.quantile_head = (
            _NonCrossingQuantileHead(
                hidden_size, n_quantiles,
                increment_bias=quantile_increment_bias,
            )
            if enforce_non_crossing else nn.Linear(hidden_size, n_quantiles)
        )

    def _split_historical_covariates(self, x):
        i = self.temperature_input_index
        temperature = None if i is None else x[..., i:i + 1]
        if self.other_covariate_indices:
            other_covariates = x[..., self.other_covariate_indices]
        else:
            other_covariates = x[..., :0]
        return temperature, other_covariates

    def _aggregate_load(self, x):
        if self.load_input_index is not None:
            i = self.load_input_index
            return x[..., i:i + 1]
        return x[..., :self.n_modes].sum(dim=-1, keepdim=True)

    def _encode_modes(self, x):
        """Encode ascending-frequency modes with independent sequence encoders."""
        mode_features = [
            encoder(x[..., i:i + 1])
            for i, encoder in enumerate(self.mode_encoders)
        ]
        return [
            norm(z + self.mode_embeddings[i].view(1, 1, -1))
            for i, (z, norm) in enumerate(
                zip(mode_features, self.mode_output_norms)
            )
        ]

    def forward(self, x, future_covariates=None):
        if x.ndim != 3:
            raise ValueError(
                "x must have shape (batch, seq_len, input_size); "
                f"got {tuple(x.shape)}"
            )
        if x.size(1) != self.seq_len or x.size(2) != self.input_size:
            raise ValueError(
                f"Expected x shape (*, {self.seq_len}, {self.input_size}); "
                f"got {tuple(x.shape)}"
            )
        if self.future_size > 0:
            if future_covariates is None:
                raise ValueError("future_size > 0 requires future_covariates")
            expected = (x.size(0), self.pred_len, self.future_size)
            if tuple(future_covariates.shape) != expected:
                raise ValueError(
                    f"Expected future_covariates shape {expected}; "
                    f"got {tuple(future_covariates.shape)}"
                )

        mode_features = self._encode_modes(x) if self.use_mode_branches else []
        temperature, other_covariates = self._split_historical_covariates(x)

        feature_streams = []
        if temperature is not None:
            temp_features = self.temperature_encoder(temperature)
            if self.temperature_film is not None:
                film = self.temperature_film(temp_features).view(
                    x.size(0), self.seq_len, self.n_modes, 2, -1
                )
                scale = 1.0 + 0.5 * torch.tanh(film[..., 0, :])
                shift = 0.1 * film[..., 1, :]
                mode_features = [
                    z * scale[..., i, :] + shift[..., i, :]
                    for i, z in enumerate(mode_features)
                ]
            feature_streams.extend(mode_features)
            feature_streams.append(temp_features)
        else:
            feature_streams.extend(mode_features)

        if self.calendar_encoder is not None:
            feature_streams.append(self.calendar_encoder(other_covariates))

        history = self.history_projection(torch.cat(feature_streams, dim=-1))
        for mixer in self.history_mixers:
            history = mixer(history)
        history = self.history_to_horizon(
            history.transpose(1, 2)
        ).transpose(1, 2)

        aggregate_load = self._aggregate_load(x)
        baseline = None
        decoder_parts = [history]
        if self.load_to_horizon is not None:
            baseline = self.load_to_horizon(
                aggregate_load.transpose(1, 2)
            ).transpose(1, 2)
            # Previous baseline-conditioned decoder retained for ablation:
            # decoder_parts.append(baseline)
            if self.condition_on_baseline:
                decoder_parts.append(
                    baseline.detach() if self.detach_baseline_conditioning
                    else baseline
                )

        if self.future_size > 0:
            future = self.future_encoder(future_covariates)
            for mixer in self.future_mixers:
                future = mixer(future)
            decoder_parts.extend([future, future_covariates])

        decoded = self.decoder_projection(torch.cat(decoder_parts, dim=-1))
        for block in self.decoder_blocks:
            decoded = block(decoded)

        residual_quantiles = self.quantile_head(self.output_norm(decoded))
        if baseline is not None:
            residual_quantiles = residual_quantiles + baseline

        return residual_quantiles


class CovariateResidualNet(MFHRFNet):
    """Adaptive load baseline plus historical/future covariate residual model.

    Removes mode encoders, mode embeddings and temperature-to-mode FiLM.
    Keeps historical temperature/calendar MLPs, history mixing and horizon
    projection, future processing, baseline conditioning and the quantile head.
    Leading modes are used only for aggregate reconstruction when no explicit
    load_input_index is supplied. No per-mode representations enter the decoder.
    """

    def __init__(self, *args, **kwargs):
        if not kwargs.get("use_load_bypass", True):
            raise ValueError("CovariateResidualNet requires use_load_bypass=True")
        kwargs["use_mode_branches"] = False
        super().__init__(*args, **kwargs)
        if not self.use_load_bypass:
            raise ValueError("CovariateResidualNet requires use_load_bypass=True")


# Compatibility aliases refer to the updated architectures, not old weights.
VMDHRFNet = MFHRFNet
MultiscaleVMDMixer = MFHRFNet
VMDMixer = MFHRFNet
AdaptiveBypassOnly = CovariateResidualNet



# New forecast-then-aggregate models.
def _check_layout(input_size, n_modes, seq_len, pred_len, future_size, width):
    if min(input_size, n_modes, seq_len, pred_len, width) < 1:
        raise ValueError('Input dimensions, lengths, n_modes and width must be positive')
    if input_size < n_modes or future_size < 0:
        raise ValueError('input_size must contain all modes; future_size cannot be negative')


def _check_inputs(x, future, input_size, seq_len, pred_len, future_size):
    if x.ndim != 3 or tuple(x.shape[1:]) != (seq_len, input_size):
        raise ValueError(f'Expected x=(B,{seq_len},{input_size}), got {tuple(x.shape)}')
    if not x.is_floating_point():
        raise ValueError('Inputs must be floating-point tensors')
    if future_size:
        expected = (x.shape[0], pred_len, future_size)
        if future is None or tuple(future.shape) != expected:
            raise ValueError(f'Expected future_covariates={expected}')
        if future.device != x.device or future.dtype != x.dtype:
            raise ValueError('Historical and future tensors must share device and dtype')
    elif future is not None:
        raise ValueError('future_covariates supplied but future_size=0')


def _ordered_levels(quantiles, n_quantiles, enforce_non_crossing):
    levels = tuple(float(q) for q in quantiles)
    if len(levels) != n_quantiles or not levels:
        raise ValueError('len(quantiles) must equal positive n_quantiles')
    if any(not 0 < q < 1 for q in levels) or any(a >= b for a,b in zip(levels,levels[1:])):
        raise ValueError('quantiles must be strictly increasing and inside (0,1)')
    if enforce_non_crossing and (len(levels)%2 == 0 or levels[len(levels)//2] != .5):
        raise ValueError('Ordered median-centred head requires odd quantiles with middle 0.5')
    return levels


def estimate_center_frequencies(modes):
    """Historical one-sided spectral centroid, (B,L,K) -> (B,K), cycles/sample.

    Explicit approximation to VMD omega. No detrending: DC is meaningful for
    the slowest mode. A zero-energy mode returns zero. Ordering is NOT changed.
    """
    if modes.ndim != 3 or modes.shape[1] < 1:
        raise ValueError('modes must have shape (B,L,K)')
    work_dtype = torch.float64 if modes.dtype == torch.float64 else torch.float32
    work = modes.to(work_dtype)
    power = torch.fft.rfft(work, dim=1).abs().square()
    f = torch.fft.rfftfreq(modes.shape[1], device=modes.device, dtype=work_dtype)
    energy = power.sum(dim=1)
    safe = energy.clamp_min(torch.finfo(work_dtype).tiny)
    omega = (power * f[None,:,None]).sum(dim=1) / safe
    return torch.where(energy > 0, omega, torch.zeros_like(omega)).to(modes.dtype)


UPSTREAM_REVISION = 'd72ba5c0d8b6d61a7e03300d396b33b42b22d914'
_UPSTREAM_HASHES = {
    'models/VMDNet.py': '13c2a66ce8f6c4083fd5d232732666c75f3a02a80c0a1bade50318df7785158e',
    'utils/vmd_utils.py': 'c8bbb6eb36fcbd875f82320e329492282db642b545327cc3f302cdac3f6a76b6',
}
_UPSTREAM_CACHE = {}
_UPSTREAM_LOCK = threading.RLock()


def _load_upstream_vmdnet(upstream_repo):
    """Import the pinned authors' files without shadowing the user's utils.py.

    Repository files are external dependencies. Nothing is downloaded at import
    or forward time. Verify source bytes (allowing CRLF line endings) and load
    under a private namespace. The sole upstream absolute utils import is
    resolved to its own helper, without modifying source or global sys.path.
    """
    location = upstream_repo or os.environ.get('VMDNET_REPO')
    if location is None:
        raise ValueError('Set upstream_repo to your VMDNet checkout, or VMDNET_REPO; '
                         'see the setup instructions at the top of this file')
    root = Path(location).expanduser().resolve()
    for rel, expected in _UPSTREAM_HASHES.items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f'Missing upstream dependency: {path}')
        actual = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if actual != expected:
            raise ValueError(f'{rel} differs from verified revision {UPSTREAM_REVISION}. '
                             'Check out that revision; upstream source was not loaded.')
    with _UPSTREAM_LOCK:
        if str(root) in _UPSTREAM_CACHE:
            return _UPSTREAM_CACHE[str(root)], str(root)
        prefix = '_frequency_upstream_' + hashlib.sha256(str(root).encode()).hexdigest()[:16]
        def load_file(name, path, importer=None):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            if importer is not None:
                module.__dict__['__builtins__'] = dict(vars(builtins), __import__=importer)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(name, None)
                raise
            return module
        helper = load_file(prefix + '_vmd_utils', root / 'utils/vmd_utils.py')
        def isolated_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == 'utils.vmd_utils' and level == 0:
                return helper
            return builtins.__import__(name, globals, locals, fromlist, level)
        module = load_file(prefix + '_model', root / 'models/VMDNet.py', isolated_import)
        _UPSTREAM_CACHE[str(root)] = module
        return module, str(root)


class VMDNet(nn.Module):
    """Adapter executing the authors' unchanged VMDNet neural modules.

    Defaults use externally computed modes and their actual center frequencies.
    Supply dictionary batches from make_vmdnet_loader(..., include_future=False).

    input_layout='raw': first input column is standardized raw load.
    input_layout='modes': first n_modes columns are additive historical modes.
    decomposition='upstream': run official VMD on load (sum input modes if needed).
    decomposition='precomputed': use input modes plus actual aligned centres;
      neural embedding/decoder/fusion remain official, preprocessing is external.

    Supply time_features=(B,L,4), or explicitly select four historical columns
    with time_feature_indices. No guessed time encodings or frequency estimates.
    Use the authors' hourly timeF preprocessing for reference experiments.
    Selecting your sine/cosine columns instead is an explicit
    input-feature adaptation, not the authors' original calendar encoding.
    """
    def __init__(self, input_size=15, seq_len=168, pred_len=24, n_modes=6,
                 hidden_size=32, num_layers=2, dropout=.2,
                 upstream_repo=None, input_layout='modes', decomposition='precomputed',
                 time_feature_indices=None, tcn_hidden_dims=None, tcn_dropout=None,
                 fusion_method='ffn', ffn_hidden_dim=64,
                 vmd_alpha=2000., vmd_tau=0., vmd_tol=1e-7):
        super().__init__()
        if input_layout not in {'raw', 'modes'} or decomposition not in {'upstream','precomputed'}:
            raise ValueError('Invalid input_layout or decomposition')
        if input_layout == 'raw' and decomposition == 'precomputed':
            raise ValueError('precomputed decomposition requires input_layout="modes"')
        load_columns = n_modes if input_layout == 'modes' else 1
        _check_layout(input_size, load_columns, seq_len, pred_len, 0, hidden_size)
        if n_modes < 1 or num_layers < 1 or hidden_size % 2:
            raise ValueError('n_modes/num_layers must be positive; upstream d_model must be even')
        if seq_len % 2 or pred_len > seq_len or seq_len > 5000:
            raise ValueError('This adapter requires even seq_len <= 5000 and pred_len <= seq_len')
        if fusion_method not in {'ffn','sum','linear'} or ffn_hidden_dim < 1:
            raise ValueError('Invalid upstream fusion settings')
        if vmd_alpha <= 0 or vmd_tol <= 0:
            raise ValueError('vmd_alpha and vmd_tol must be positive')
        dims = tuple(tcn_hidden_dims) if tcn_hidden_dims is not None else (hidden_size,)*num_layers
        if not dims or any(d < 1 for d in dims):
            raise ValueError('tcn_hidden_dims must be nonempty positive widths')
        if time_feature_indices is not None:
            indices = tuple(time_feature_indices)
            if len(indices) != 4 or len(set(indices)) != 4 or any(i<load_columns or i>=input_size for i in indices):
                raise ValueError('Select exactly four distinct non-load historical columns')
        else:
            indices = None
        module, resolved = _load_upstream_vmdnet(upstream_repo)
        self.upstream_repo = resolved
        self.upstream_revision = UPSTREAM_REVISION
        self.input_size,self.seq_len,self.pred_len = input_size,seq_len,pred_len
        self.n_modes,self.future_size,self.n_quantiles = n_modes,0,1
        self.task = 'point'
        self.input_layout,self.decomposition = input_layout,decomposition
        self.load_columns = load_columns
        self.time_feature_indices = indices
        self.upstream_config = dict(vmd_K=n_modes,vmd_alpha=vmd_alpha,vmd_tau=vmd_tau,
            vmd_tol=vmd_tol,device='cpu',enc_in=1,d_model=hidden_size,embed='timeF',freq='h',
            dropout=dropout,pred_len=pred_len,tcn_hidden_dims=list(dims),
            tcn_dropout=dropout if tcn_dropout is None else tcn_dropout,
            fusion_method=fusion_method,ffn_hidden_dim=ffn_hidden_dim)
        self.core = module.VMDNet(SimpleNamespace(**self.upstream_config))

    def _time_inputs(self, x, time_features):
        if time_features is not None and self.time_feature_indices is not None:
            raise ValueError('Use time_features OR time_feature_indices, not both')
        if time_features is None:
            if self.time_feature_indices is None:
                raise ValueError('Supply time_features=(B,L,4) or select time_feature_indices')
            time_features = x[...,self.time_feature_indices]
        if tuple(time_features.shape) != (x.shape[0],self.seq_len,4):
            raise ValueError('Hourly upstream VMDNet requires time_features=(B,L,4)')
        return time_features.to(device=x.device,dtype=x.dtype)

    def forward_components(self,x,future_covariates=None,*,center_frequencies=None,time_features=None):
        _check_inputs(x,future_covariates,self.input_size,self.seq_len,self.pred_len,0)
        if x.dtype != torch.float32:
            raise ValueError('Upstream VMD uses float32; use float32 inputs and model weights')
        marks = self._time_inputs(x,time_features)
        if self.decomposition == 'upstream':
            if center_frequencies is not None:
                raise ValueError('Upstream decomposition computes omega; use precomputed to supply it')
            raw = x[...,:self.n_modes].sum(-1,keepdim=True) if self.input_layout=='modes' else x[...,:1]
            # Exact authors' decomposition, including their mode ordering.
            modes, omega = self.core.vmd(raw)
        else:
            if center_frequencies is None:
                raise ValueError('Precomputed modes require actual aligned center_frequencies=(B,K)')
            omega = center_frequencies.to(device=x.device,dtype=x.dtype)
            if tuple(omega.shape) != (x.shape[0],self.n_modes):
                raise ValueError('center_frequencies must have shape (B,K)')
            if not torch.isfinite(omega).all() or (omega<0).any() or (omega>.5).any():
                raise ValueError('center_frequencies must be cycles/sample in [0,0.5]')
            modes = x[...,:self.n_modes].transpose(1,2).unsqueeze(-1)
        # These are the actual upstream modules in the original forward order.
        embedded = self.core.embedding(modes,marks,omega)
        decoded = self.core.decoder(embedded)
        point = self.core.fusion(decoded)
        if tuple(point.shape) != (x.shape[0],self.pred_len,1):
            raise RuntimeError('Unexpected upstream point-output shape')
        return {'point_forecast':point,'components':decoded.squeeze(-1).transpose(1,2),
                'center_frequencies':omega,'historical_modes':modes.squeeze(-1).transpose(1,2)}

    def forward(self,x,future_covariates=None,*,center_frequencies=None,time_features=None):
        return self.forward_components(x,future_covariates,
            center_frequencies=center_frequencies,time_features=time_features)['point_forecast']


class _ConditionalQuantileReadout(nn.Module):
    """Small per-horizon quantile correction, shared by both NEW quantile models.

    No history-wide mixer/raw-load bypass. The head sees component forecasts,
    the point trajectory, history mode mean/std/last, covariate summaries and
    horizon-aligned future features. Median and interval corrections are learned.
    """
    def __init__(self,n_modes,historical_size,future_size,hidden_size,n_quantiles,
                 dropout,decoder_layers,enforce_non_crossing,increment_bias):
        super().__init__()
        if decoder_layers<0:
            raise ValueError('decoder_layers cannot be negative')
        self.n_modes=n_modes
        self.historical_size=historical_size
        self.future_size=future_size
        summary_size=3*n_modes+2*historical_size
        self.summary=nn.Sequential(nn.Linear(summary_size,hidden_size),nn.GELU(),nn.Dropout(dropout))
        self.future=nn.Sequential(nn.Linear(future_size,hidden_size),nn.GELU(),nn.Dropout(dropout)) if future_size else None
        input_width=1+n_modes+hidden_size+(hidden_size+future_size if future_size else 0)
        self.projection=nn.Sequential(nn.Linear(input_width,hidden_size),nn.GELU(),nn.Dropout(dropout))
        self.blocks=nn.Sequential(*[_ResidualMLP(hidden_size,dropout) for _ in range(decoder_layers)])
        self.head=_NonCrossingQuantileHead(hidden_size,n_quantiles,increment_bias) if enforce_non_crossing else nn.Linear(hidden_size,n_quantiles)

    def forward(self,point,components,modes,history,future):
        stats=[modes.mean(1),modes.std(1,unbiased=False),modes[:,-1]]
        if self.historical_size:
            stats.extend([history.mean(1),history[:,-1]])
        summary=self.summary(torch.cat(stats,dim=-1))[:,None,:].expand(-1,point.shape[1],-1)
        parts=[point,components,summary]
        if self.future is not None:
            parts.extend([self.future(future),future])
        correction=self.head(self.blocks(self.projection(torch.cat(parts,dim=-1))))
        return point+correction,correction


class VMDNetQuantile(nn.Module):
    """Actual upstream VMDNet backbone plus our aggregate quantile readout.

    Defaults input_layout='modes', decomposition='precomputed' use the
    15-channel pipeline and actual cached center_frequencies. No VMD is run
    inside forward. Set decomposition='upstream' only for a reference run.
    Four time-feature inputs must be selected/provided explicitly. Historical
    temperature/calendar summaries and future calendar condition our readout.
    """
    def __init__(self,input_size=15,seq_len=168,pred_len=24,n_modes=6,
                 hidden_size=32,num_layers=2,dropout=.2,future_size=8,
                 n_quantiles=7,quantiles=DEFAULT_QUANTILES,decoder_layers=1,
                 enforce_non_crossing=True,quantile_increment_bias=-3.,
                 upstream_repo=None,input_layout='modes',decomposition='precomputed',
                 time_feature_indices=None,tcn_hidden_dims=None,tcn_dropout=None,
                 fusion_method='ffn',ffn_hidden_dim=64,
                 vmd_alpha=2000.,vmd_tau=0.,vmd_tol=1e-7):
        super().__init__()
        self.quantiles=_ordered_levels(quantiles,n_quantiles,enforce_non_crossing)
        if future_size < 0:
            raise ValueError('future_size cannot be negative')
        self.input_size,self.seq_len,self.pred_len=input_size,seq_len,pred_len
        self.future_size,self.n_modes,self.n_quantiles=future_size,n_modes,n_quantiles
        self.task='quantile'
        self.backbone=VMDNet(input_size=input_size,seq_len=seq_len,pred_len=pred_len,
            n_modes=n_modes,hidden_size=hidden_size,num_layers=num_layers,dropout=dropout,
            upstream_repo=upstream_repo,input_layout=input_layout,decomposition=decomposition,
            time_feature_indices=time_feature_indices,tcn_hidden_dims=tcn_hidden_dims,
            tcn_dropout=tcn_dropout,fusion_method=fusion_method,ffn_hidden_dim=ffn_hidden_dim,
            vmd_alpha=vmd_alpha,vmd_tau=vmd_tau,vmd_tol=vmd_tol)
        self.upstream_repo=self.backbone.upstream_repo
        self.upstream_revision=UPSTREAM_REVISION
        self.readout=_ConditionalQuantileReadout(n_modes,input_size-self.backbone.load_columns,
            future_size,hidden_size,n_quantiles,dropout,decoder_layers,
            enforce_non_crossing,quantile_increment_bias)

    def forward_components(self,x,future_covariates=None,*,center_frequencies=None,time_features=None):
        _check_inputs(x,future_covariates,self.input_size,self.seq_len,self.pred_len,self.future_size)
        result=self.backbone.forward_components(x,center_frequencies=center_frequencies,
                                                time_features=time_features)
        q,r=self.readout(result['point_forecast'],result['components'],result['historical_modes'],
                         x[...,self.backbone.load_columns:],future_covariates)
        return {**result,'quantiles':q,'quantile_correction':r}

    def forward(self,x,future_covariates=None,*,center_frequencies=None,time_features=None):
        return self.forward_components(x,future_covariates,
            center_frequencies=center_frequencies,time_features=time_features)['quantiles']


class AdditiveQuantileNet(nn.Module):
    """Independent mode-conditioned forecasts -> exact SUM -> aggregate quantiles.

    No raw-load bypass. No sum of component quantiles. Point components are
    learned end-to-end through aggregate QL, not per-mode supervised targets.
    covariate_integration: 'branches', 'quantiles', 'both', or 'none'. Historical
    temperature and calendar use the same encoder here; no forced Mode-1-only
    temperature relationship. Future inputs are only what the caller supplies.
    """
    def __init__(self,input_size=15,seq_len=168,pred_len=24,n_modes=6,branch_size=8,
                 hidden_size=32,dropout=.2,future_size=8,n_quantiles=7,
                 quantiles=DEFAULT_QUANTILES,decoder_layers=1,
                 enforce_non_crossing=True,quantile_increment_bias=-3.,
                 mode_encoder_types=('mlp','tcn','tcn','cnn','cnn','linear'),
                 mode_temporal_hidden_size=32,low_tcn_dilations=(1,2,4,8),
                 mode_kernel_sizes=(15,11,7,5,3,3),covariate_integration='both'):
        super().__init__()
        _check_layout(input_size,n_modes,seq_len,pred_len,future_size,hidden_size)
        self.quantiles=_ordered_levels(quantiles,n_quantiles,enforce_non_crossing)
        if branch_size<1 or mode_temporal_hidden_size<1:
            raise ValueError('Branch dimensions must be positive')
        if len(mode_encoder_types)!=n_modes or any(t not in {'mlp','tcn','gru','cnn','linear'} for t in mode_encoder_types):
            raise ValueError('Provide one valid encoder type per mode')
        if len(mode_kernel_sizes)!=n_modes or any(k<1 or k%2==0 for k in mode_kernel_sizes):
            raise ValueError('Provide one positive odd kernel size per mode')
        if not low_tcn_dilations or any(d<1 for d in low_tcn_dilations):
            raise ValueError('Dilations must be positive')
        if covariate_integration not in {'branches','quantiles','both','none'}:
            raise ValueError('Invalid covariate_integration')
        self.input_size,self.seq_len,self.pred_len=input_size,seq_len,pred_len
        self.n_modes,self.future_size,self.n_quantiles=n_modes,future_size,n_quantiles
        self.mode_encoder_types=tuple(mode_encoder_types)
        self.task='quantile'
        self.branch_covariates=covariate_integration in {'branches','both'}
        self.quantile_covariates=covariate_integration in {'quantiles','both'}
        self.mode_encoders=nn.ModuleList()
        for i,kind in enumerate(mode_encoder_types):
            if kind=='mlp': enc=_TemporalMLPModeEncoder(seq_len,branch_size,mode_temporal_hidden_size,dropout)
            elif kind=='tcn': enc=_PeriodicModeTCNEncoder(branch_size,low_tcn_dilations,dropout)
            elif kind=='gru': enc=_GRUModeEncoder(branch_size,dropout)
            elif kind=='cnn': enc=_LocalModeCNNEncoder(branch_size,mode_kernel_sizes[i],dropout)
            else: enc=_LinearModeEncoder(branch_size,dropout)
            self.mode_encoders.append(enc)
        historical_size=input_size-n_modes
        self.historical_condition=nn.Sequential(nn.Linear(historical_size,branch_size),nn.GELU()) if self.branch_covariates and historical_size else None
        self.future_condition=nn.Sequential(nn.Linear(future_size,branch_size),nn.GELU()) if self.branch_covariates and future_size else None
        self.historical_film=nn.ModuleList([nn.Linear(branch_size,2*branch_size) for _ in range(n_modes)]) if self.historical_condition is not None else nn.ModuleList()
        self.future_film=nn.ModuleList([nn.Linear(branch_size,2*branch_size) for _ in range(n_modes)]) if self.future_condition is not None else nn.ModuleList()
        self.horizon_projections=nn.ModuleList([nn.Linear(seq_len,pred_len) for _ in range(n_modes)])
        self.point_heads=nn.ModuleList([nn.Linear(branch_size,1) for _ in range(n_modes)])
        self.readout=_ConditionalQuantileReadout(n_modes,historical_size if self.quantile_covariates else 0,
                     future_size if self.quantile_covariates else 0,hidden_size,n_quantiles,dropout,
                     decoder_layers,enforce_non_crossing,quantile_increment_bias)

    @staticmethod
    def _condition(z,condition,layer):
        scale,shift=layer(condition).chunk(2,dim=-1)
        return z*(1+.1*torch.tanh(scale))+.1*shift

    def forward_components(self,x,future_covariates=None):
        _check_inputs(x,future_covariates,self.input_size,self.seq_len,self.pred_len,self.future_size)
        past=self.historical_condition(x[...,self.n_modes:]) if self.historical_condition is not None else None
        future=self.future_condition(future_covariates) if self.future_condition is not None else None
        forecasts=[]
        for i,encoder in enumerate(self.mode_encoders):
            z=encoder(x[...,i:i+1])
            if past is not None: z=self._condition(z,past,self.historical_film[i])
            z=self.horizon_projections[i](z.transpose(1,2)).transpose(1,2)
            if future is not None: z=self._condition(z,future,self.future_film[i])
            forecasts.append(self.point_heads[i](z))
        components=torch.cat(forecasts,dim=-1)
        point=components.sum(dim=-1,keepdim=True)
        q,r=self.readout(point,components,x[...,:self.n_modes],
                         x[...,self.n_modes:] if self.quantile_covariates else None,
                         future_covariates if self.quantile_covariates else None)
        return {'components':components,'point_forecast':point,
                'quantiles':q,'quantile_correction':r}

    def forward(self,x,future_covariates=None):
        return self.forward_components(x,future_covariates)['quantiles']


_MODELS = {
    'VMDNet': VMDNet,
    'VMDNetQuantile': VMDNetQuantile,
    'AdditiveQuantileNet': AdditiveQuantileNet,
    'MFHRFNet': MFHRFNet,
    'CovariateResidualNet': CovariateResidualNet,
    'VMDMixer': MFHRFNet,
    'VMDHRFNet': MFHRFNet,
    'BypassOnly': CovariateResidualNet,
}


def get_model(model_type, input_size=None, seq_len=168, output_size=None, **kwargs):
    """Construct only models in this module; unknown options fail explicitly.

    output_size and pred_len are aliases. Constructor keyword settings are
    retained on model.factory_config for unambiguous checkpoint rebuilding.
    Existing models.py get_model calls may contain irrelevant options for other
    families; remove those rather than relying on silently ignored arguments.
    """
    if model_type not in _MODELS:
        raise ValueError(f'Unknown model {model_type!r}; choose {tuple(_MODELS)}')
    pred_len=kwargs.pop('pred_len',None)
    if output_size is not None and pred_len is not None and output_size!=pred_len:
        raise ValueError('output_size and pred_len disagree')
    horizon=output_size if output_size is not None else pred_len if pred_len is not None else 24
    if input_size is None: input_size=1 if model_type=='VMDNet' and kwargs.get('input_layout')=='raw' else 15
    cfg=dict(input_size=input_size,seq_len=seq_len,pred_len=horizon,**kwargs)
    levels=None
    if model_type=='VMDNet':
        if cfg.pop('future_size',0)!=0 or cfg.pop('n_quantiles',1)!=1:
            raise ValueError('VMDNet is a point reference; use VMDNetQuantile for future covariates/quantiles')
    elif _MODELS[model_type] in {MFHRFNet,CovariateResidualNet}:
        levels=tuple(cfg.pop('quantiles',DEFAULT_QUANTILES))
        cfg.setdefault('n_quantiles',len(levels))
        _ordered_levels(levels,cfg['n_quantiles'],cfg.get('enforce_non_crossing',True))
    elif 'quantiles' in cfg:
        cfg.setdefault('n_quantiles',len(cfg['quantiles']))
    model=_MODELS[model_type](**cfg)
    if model_type!='VMDNet':
        model.task='quantile'
        if levels is not None: model.quantiles=levels
    saved_cfg=dict(cfg)
    if hasattr(model,'upstream_repo'):
        saved_cfg['upstream_repo']=model.upstream_repo
        backbone=model.backbone if hasattr(model,'backbone') else model
        saved_cfg['input_layout']=backbone.input_layout
        saved_cfg['decomposition']=backbone.decomposition
    if levels is not None: saved_cfg['quantiles']=levels
    model.factory_config={'model_type':model_type,**saved_cfg}
    return model


class QuantileLoss(nn.Module):
    """Equally weighted pinball loss over all samples, horizons and quantiles."""
    def __init__(self,quantiles=DEFAULT_QUANTILES):
        super().__init__()
        levels=_ordered_levels(quantiles,len(quantiles),False)
        self.register_buffer('q',torch.tensor(levels,dtype=torch.float32))

    def forward(self,y_true,y_pred):
        if y_true.ndim==y_pred.ndim and y_true.shape[-1]==1:
            y_true=y_true.squeeze(-1)
        if y_pred.shape[:-1]!=y_true.shape or y_pred.shape[-1]!=len(self.q):
            raise ValueError('Expected target=(B,H), prediction=(B,H,len(quantiles))')
        e=y_true.unsqueeze(-1)-y_pred
        q=self.q.to(device=y_pred.device,dtype=y_pred.dtype)
        return torch.maximum(q*e,(q-1)*e).mean()


def _frequency_batch(model,batch,device):
    extras={}
    if isinstance(batch,dict):
        x,y=batch['x'],batch['y']
        future=batch.get('future_covariates')
        if 'center_frequencies' in batch:
            extras['center_frequencies']=batch['center_frequencies'].to(device)
        if 'time_features' in batch:
            extras['time_features']=batch['time_features'].to(device)
    elif len(batch)==3:
        x,future,y=batch
    elif len(batch)==2:
        x,y=batch
        future=None
    else:
        raise ValueError('Batch must be (x,y), (x,future,y), or documented dictionary')
    x,y=x.to(device),y.to(device)
    future=future.to(device) if future is not None else None
    prediction=model(x,future_covariates=future,**extras)
    if y.ndim==3 and y.shape[-1]==1: y=y.squeeze(-1)
    if y.ndim!=2 or tuple(prediction.shape[:2])!=tuple(y.shape):
        raise ValueError('Expected target=(B,H) or (B,H,1), prediction=(B,H,Q)')
    return prediction,y


def make_vmdnet_loader(loader, *, include_future=True):
    """View an existing RollingVMDDataset loader with actual frequency metadata.

    Requires the accompanying updated utils.BatchedVMDCollate. It shares the
    original collate's mode AND frequency caches, never decomposes in the model.
    Does not alter the original loader's tuple batches. num_workers must be 0
    so both views really share one cache. Each split needs its own collate.
    The batch sampler is shared: its RNG advances when either loader is used.
    Reset the experimental seed/generator consistently between training runs.
    Use include_future=False for point VMDNet; True for VMDNetQuantile.
    """
    from torch.utils.data import DataLoader
    if loader.num_workers != 0:
        raise ValueError('Use num_workers=0 to share cached decomposition metadata')
    if not hasattr(loader.collate_fn, 'with_center_frequencies'):
        raise TypeError('Recreate loaders using the updated utils.BatchedVMDCollate')
    if getattr(loader.dataset, 'target_mode', None) != 'raw':
        raise ValueError('Expected RollingVMDDataset with target_mode=raw')
    collate = loader.collate_fn.with_center_frequencies(include_future=include_future)
    return DataLoader(loader.dataset, batch_sampler=loader.batch_sampler,
                      collate_fn=collate, num_workers=0, pin_memory=loader.pin_memory,
                      generator=loader.generator)


@torch.inference_mode()
def predict_frequency_model(model, loader, *, device=None, scaler=None):
    """Return numpy (predictions[N,H,Q], targets[N,H]) from tuple/dict batches.

    Pass a chronological loader (shuffle=False, drop_last=False) for CQR. If
    scaler is provided it must be the fitted single-load StandardScaler or
    another sklearn scaler supporting inverse_transform of a single column.
    With scaler=None, outputs remain on the model input/target scale. No
    decomposition or training is triggered here except the loader's cache misses
    (or an explicitly selected legacy upstream model). Restores model train/eval
    mode after inference. The model must already reside on the requested device.
    """
    import numpy as np
    device=torch.device(device or next(model.parameters()).device)
    was_training=model.training
    predictions,targets=[],[]
    model.eval()
    try:
        for batch in loader:
            pred,y=_frequency_batch(model,batch,device)
            predictions.append(pred.detach().cpu().numpy())
            targets.append(y.detach().cpu().numpy())
    finally:
        model.train(was_training)
    if not predictions:
        raise ValueError('Inference loader is empty')
    p,y=np.concatenate(predictions),np.concatenate(targets)
    if scaler is not None:
        if getattr(scaler,'n_features_in_',1)!=1:
            raise ValueError('Use the training-fitted single-load scaler')
        p=scaler.inverse_transform(p.reshape(-1,1)).reshape(p.shape)
        y=scaler.inverse_transform(y.reshape(-1,1)).reshape(y.shape)
    return p,y


def train_frequency_model(model,train_loader,val_loader,*,epochs=200,lr=1e-4,
                          weight_decay=.01,es_patience=12,es_min_delta=0.,
                          scheduler_patience=3,scheduler_factor=.5,min_lr=1e-6,
                          gradient_clip_val=1.,quantiles=None,device=None,
                          checkpoint_path=None,verbose=True):
    """Optional standalone trainer; no changes to the existing train.py.

    Point VMDNet uses aggregate MSE; probabilistic models use ONLY equal-weight
    QL. The mode forecasts receive gradients from that aggregate objective.
    Supply the same split/settings for comparable models. This function does
    not reset RNGs or impose deterministic execution. Seed before constructing
    models/loaders, as in your experiment protocol. epochs=200 is a maximum.

    Saves a checkpoint bundle at each validation improvement, then restores
    the best state (deep copy). model.training_history retains epoch LR and
    losses; return contract matches your four existing result variables.
    """
    if epochs<1 or lr<=0 or weight_decay<0 or es_min_delta<0:
        raise ValueError('Invalid training hyperparameters')
    if scheduler_patience<0 or not 0<scheduler_factor<1 or not 0<=min_lr<=lr:
        raise ValueError('Invalid scheduler parameters')
    if es_patience is not None and es_patience<=scheduler_patience:
        raise ValueError('es_patience must exceed scheduler_patience to allow LR refinement')
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model=model.to(device)
    point=getattr(model,'task','quantile')=='point' or isinstance(model,VMDNet)
    declared=getattr(model,'quantiles',DEFAULT_QUANTILES)
    levels=tuple(quantiles) if quantiles is not None else tuple(declared)
    if not point and hasattr(model,'quantiles') and levels!=tuple(model.quantiles):
        raise ValueError('Training quantiles must match model quantiles')
    criterion=nn.MSELoss() if point else QuantileLoss(levels).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,mode='min',factor=scheduler_factor,patience=scheduler_patience,
        threshold=es_min_delta,threshold_mode='abs',min_lr=min_lr)
    if checkpoint_path is not None:
        checkpoint_path=Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True,exist_ok=True)
    train_losses,val_losses=[],[]
    history=[]
    best=float('inf')
    best_state=None
    best_epoch=0
    bad_epochs=0
    for epoch in range(epochs):
        epoch_lr=optimizer.param_groups[0]['lr']
        epoch_losses=[]
        for loader,training in ((train_loader,True),(val_loader,False)):
            model.train(training)
            total=0.
            count=0
            with torch.set_grad_enabled(training):
                for batch in loader:
                    if training: optimizer.zero_grad(set_to_none=True)
                    pred,y=_frequency_batch(model,batch,device)
                    loss=criterion(pred[...,0],y) if point else criterion(y,pred)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss at epoch {epoch+1}')
                    if training:
                        loss.backward()
                        if gradient_clip_val is not None and gradient_clip_val>0:
                            nn.utils.clip_grad_norm_(model.parameters(),gradient_clip_val)
                        optimizer.step()
                    total+=loss.detach().item()*y.numel()
                    count+=y.numel()
            if not count: raise ValueError('Training and validation loaders must be nonempty')
            epoch_losses.append(total/count)
        train_loss,val_loss=epoch_losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        history.append({'epoch':epoch+1,'train_loss':train_loss,'val_loss':val_loss,
                        'lr':epoch_lr,'next_lr':optimizer.param_groups[0]['lr']})
        if val_loss<best-es_min_delta:
            best=val_loss
            best_epoch=epoch+1
            bad_epochs=0
            best_state=copy.deepcopy(model.state_dict())
            if checkpoint_path is not None:
                torch.save({'schema_version':2,'upstream_revision':getattr(model,'upstream_revision',None),'model_config':getattr(model,'factory_config',None),
                            'state_dict':best_state,'best_epoch':best_epoch,'best_loss':best,
                            'quantiles':None if point else levels,
                            'objective':'mse' if point else 'equal_weight_ql'},checkpoint_path)
        else:
            bad_epochs+=1
        if verbose:
            print(f'Epoch {epoch+1}: train={train_loss:.6f} val={val_loss:.6f} lr={epoch_lr:.3g}')
        if es_patience is not None and bad_epochs>=es_patience: break
    model.load_state_dict(best_state,strict=True)
    model.eval()
    model.training_history=history
    model.best_epoch=best_epoch
    if verbose: print(f'Best epoch {best_epoch}: {best:.6f}')
    return model,train_losses,val_losses,best


def load_frequency_checkpoint(path,device='cpu',*,upstream_repo=None):
    """Rebuild a get_model-created model from a saved constructor/weights bundle.

    Bundles support weights_only=True; no dynamically imported model classes.
    Returns an eval-mode model with best_epoch and best_loss metadata.
    upstream_repo optionally relocates the pinned checkout used by VMDNet.
    """
    bundle=torch.load(path,map_location=device,weights_only=True)
    if bundle.get('schema_version') not in {1,2} or not bundle.get('model_config'):
        raise ValueError('Checkpoint lacks factory config; construct a matching model and '
                         'load its state_dict explicitly')
    cfg=dict(bundle['model_config'])
    official=cfg['model_type'] in {'VMDNet','VMDNetQuantile'}
    if official and bundle.get('upstream_revision')!=UPSTREAM_REVISION:
        raise ValueError('This checkpoint predates the official backbone or uses another revision; retrain it')
    if official:
        # Old bundles omitted constructor defaults: preserve their upstream path.
        cfg.setdefault('decomposition', 'upstream')
        cfg.setdefault('input_layout', 'raw' if cfg['model_type']=='VMDNet' else 'modes')
    if upstream_repo is not None:
        if not official: raise ValueError('upstream_repo is only relevant to VMDNet checkpoints')
        cfg['upstream_repo']=str(upstream_repo)
    model=get_model(**cfg).to(device)
    model.load_state_dict(bundle['state_dict'],strict=True)
    model.eval()
    model.best_epoch=bundle['best_epoch']
    model.best_loss=bundle['best_loss']
    return model


__all__ = ['VMDNet','VMDNetQuantile','AdditiveQuantileNet','MFHRFNet',
           'CovariateResidualNet','get_model','QuantileLoss','train_frequency_model',
           'load_frequency_checkpoint','estimate_center_frequencies',
           'make_vmdnet_loader','predict_frequency_model']


if __name__=='__main__':
    # Small CPU shape demo. This is not a forecasting benchmark.
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--upstream-repo',default=None)
    options=parser.parse_args()
    torch.manual_seed(7)
    x=torch.randn(2,168,15)
    future=torch.randn(2,24,8)
    for name in ('AdditiveQuantileNet','MFHRFNet','CovariateResidualNet'):
        model=get_model(name,input_size=15,future_size=8,hidden_size=32,
                        branch_size=8,dropout=.1).eval()
        with torch.no_grad(): prediction=model(x,future)
        print(name,tuple(prediction.shape))
    if options.upstream_repo:
        reference=get_model('VMDNet',input_size=1,input_layout='raw',decomposition='upstream',upstream_repo=options.upstream_repo,
                            hidden_size=32).eval()
        marks=torch.randn(2,168,4)
        with torch.no_grad(): prediction=reference(x[...,:6].sum(-1,keepdim=True),time_features=marks)
        print('Official VMDNet point model',tuple(prediction.shape))
        model=get_model('VMDNetQuantile',decomposition='upstream',upstream_repo=options.upstream_repo,
                        time_feature_indices=(7,8,9,10)).eval()
        with torch.no_grad(): prediction=model(x,future)
        print('Official VMDNet + our quantile adaptation',tuple(prediction.shape))
    else:
        print('To include official VMDNet, provide --upstream-repo PATH')
