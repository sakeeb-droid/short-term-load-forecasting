"""Probabilistic baselines; optional future covariates for TiDE and TSMixer-Ext.

Input contract
--------------
x: (B,L,F) = [raw standardized load, historical observed covariates,
              historical known-future covariates]. No VMD modes/decomposition.
y: (B,H) or (B,H,1) = raw load on the SAME training-fitted scale.
future: (B,H,F_future) includes only information available at the forecast origin.
In TiDE/TSMixer-Ext the last F_future history channels must match future channel order.
Other models can see historical temperature/calendar but cannot see future values.

Training mirrors frequency_models.train_frequency_model: model INSTANCE, AdamW,
equal-weight pinball loss, validation ReduceLROnPlateau, gradient clipping,
early stopping, copy.deepcopy best weights, one verbose line per epoch and
(model, train_loss, val_loss, best_loss). Training does not change the seed.
Use get_model -> train_model -> load_checkpoint -> predict_model. Existing
train.py with its name-based factory interface is not used by this module.

A shared loader may return (x,future,y); the trainer/predictor passes future only
to future-enabled TiDE or TSMixer-Ext, reports that routing, and drops it before any
other model call. Direct historical-model calls with future raise ValueError.
Dictionary batches use x, y, and optional future_covariates; decomposition
metadata is explicitly rejected. Quantile levels are stored in checkpoints.
Unconstrained heads are preserved by default; enforce_non_crossing=True opts
into an ordered head transform consistently across all baselines. It does not
promise coverage. Do not silently sort crossed forecasts before reporting QL.

Architectures
-------------
GRU/LSTM (uni/bidirectional), TCN, CNN, iTransformer, TiDE, TimeXer, TSMixer-Ext.
Bidirectional RNNs use BOTH final directions. TimeXer uses MS mode with raw load
as target (target_index=0). iTransformer/TiDE retain the uploaded native forecast
backbones and multivariate-to-load quantile heads; these are probabilistic
adaptations. TiDE with future_size=0 preserves the historical-only implementation;
future_size>0 enables its native covariate encoder and temporal conditioning.
TSMixer is an alias for TSMixer-Ext, not the plain historical-only TSMixer.
All frequency models and their factory options have been removed.

Dependencies (lazy imports)
---------------------------
PyTorch, NumPy; TCN needs pytorch-tcn, TSMixer-Ext needs pytorch-tsmixer.
iTransformer/TiDE/TimeXer retain your existing tslib_models.py with classes
TSLibiTransformer, TSLibTiDE, TSLibTimeXer and their forward(x) interface. This
file does not download, replace, or silently approximate those backbones.
Future-aware TiDE accesses the registered native TSLib Model inside TSLibTiDE,
configures its covariate input width, and calls its four-input forward directly.
The future-aware path removes the native decoder's scalar LayerNorm: normalizing
one output value erases its learned signal and otherwise defeats conditioning.
No edit to tslib_models.py is needed for the standard registered TSLib wrapper.
An incompatible/custom backbone raises an explicit error instead of ignoring
future features. Retrain after enabling future covariates.
New architecture/config checkpoint bundles are not interchangeable with old
state_dict-only checkpoints; retrain changed baselines.

Example
-------
    model = get_model('TSMixer-Ext', input_size=10, future_size=8,
                      seq_len=168, output_size=24, hidden_size=32)
    model, train_loss, val_loss, best_loss = train_model(
        model, train_loader, val_loader, lr=1e-4,
        checkpoint_path='checkpoints_raw/TSMixerExt_best.pt')
    model = load_checkpoint('checkpoints_raw/TSMixerExt_best.pt', device='cpu')
    y_pred, y_true = predict_model(model, test_loader, scaler=scaler_load)

TiDE accepts the same future_size=8 configuration and three-item loaders.
For other models omit future_size. Reuse the same three-item loaders if desired.
Train/scaler/model selection must precede the held-out evaluation period.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import inspect
import math
import importlib
from pathlib import Path


def _optional(module, name):
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ImportError(f"This model requires {module}.{name}. Keep your existing "
                          "tslib_models.py for TSLib models; install pytorch-tcn / "
                          "pytorch-tsmixer for TCN / TSMixer-Ext.") from exc


DEFAULT_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def _levels(quantiles, n_quantiles):
    q = tuple(float(v) for v in quantiles)
    if len(q) != n_quantiles or not q or any(not math.isfinite(v) or not 0 < v < 1 for v in q) or any(a >= b for a,b in zip(q,q[1:])):
        raise ValueError("quantiles must match n_quantiles and increase strictly inside (0,1)")
    return q


class _ForecastModel(nn.Module):
    """Common input validation and an optional ordered-quantile transform."""
    def _setup(self, input_size, seq_len, pred_len, n_quantiles, future_size=0):
        if any(int(v) != v or v < 1 for v in (input_size,seq_len,pred_len,n_quantiles)):
            raise ValueError("input_size, seq_len, pred_len and n_quantiles must be positive integers")
        if int(future_size) != future_size or future_size < 0:
            raise ValueError("future_size must be a nonnegative integer")
        self.input_size, self.seq_len, self.pred_len = input_size,seq_len,pred_len
        self.n_quantiles, self.future_size = n_quantiles,future_size
        self.task = 'quantile'
        self.enforce_non_crossing = False

    def _check(self, x, future):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.seq_len,self.input_size):
            raise ValueError(f"Expected history (B,{self.seq_len},{self.input_size}); got {tuple(x.shape)}")
        if self.future_size:
            if future is None or tuple(future.shape) != (x.shape[0],self.pred_len,self.future_size):
                raise ValueError(f"Expected future covariates (B,{self.pred_len},{self.future_size})")
        elif future is not None:
            raise ValueError("This model has future_size=0. Use train_model/predict_model "
                             "to route a shared three-item loader automatically.")

    def _finish(self, raw):
        if raw.ndim != 3 or tuple(raw.shape[1:]) != (self.pred_len,self.n_quantiles):
            raise RuntimeError("Backbone returned an unexpected forecast shape")
        if not self.enforce_non_crossing or self.n_quantiles == 1:
            return raw
        anchor = min(range(self.n_quantiles),key=lambda i:abs(self.quantiles[i]-.5))
        mid=raw[...,anchor:anchor+1]
        lower=mid-torch.flip(torch.cumsum(torch.flip(F.softplus(raw[...,:anchor]),[-1]),-1),[-1])
        upper=mid+torch.cumsum(F.softplus(raw[...,anchor+1:]),-1)
        return torch.cat((lower,mid,upper),dim=-1)


class _TSLibConfigs:
    """Minimal namespace object standing in for the argparse-style `configs`
    thuml/Time-Series-Library's models expect -- lets callers keep using
    get_model()'s plain kwargs instead of building one themselves."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


# ----------------------------
# BiGRU / GRU
# ----------------------------
class GRU(_ForecastModel):
    """GRU encoder with a direct multi-horizon quantile head. Historical inputs only.
    Bidirectional variants combine final forward and backward states."""

    def __init__(
        self,
        input_size: int,
        pred_len: int = 24,
        bidirectional: bool = True,
        hidden_size: int = 64,
        num_layers: int = 2,
        n_quantiles: int = 7,
        dropout: float = 0.2,
        future_size: int = 0,
        seq_len: int = 168,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size != 0:
            raise ValueError("Only TiDE and TSMixer-Ext may have future_size > 0")
        self.pred_len = pred_len
        self.n_quantiles = n_quantiles
        self.future_size = future_size
        self.gru = nn.GRU(
            input_size, hidden_size, num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, pred_len * n_quantiles)

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        _, state = self.gru(x)
        directions = 2 if self.gru.bidirectional else 1
        h = state.reshape(self.gru.num_layers, directions, x.size(0), -1)[-1]
        h = self.dropout(h.transpose(0, 1).reshape(x.size(0), -1))
        h = self.fc(h)
        return self._finish(h.view(h.size(0), self.pred_len, self.n_quantiles))


# ----------------------------
# BiLSTM / LSTM
# ----------------------------
class LSTM(_ForecastModel):
    """LSTM encoder with a direct multi-horizon quantile head. Historical inputs only.
    Bidirectional variants combine final forward and backward states."""

    def __init__(
        self,
        input_size: int,
        pred_len: int = 24,
        bidirectional: bool = True,
        hidden_size: int = 64,
        num_layers: int = 2,
        n_quantiles: int = 7,
        dropout: float = 0.2,
        future_size: int = 0,
        seq_len: int = 168,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size != 0:
            raise ValueError("Only TiDE and TSMixer-Ext may have future_size > 0")
        self.pred_len = pred_len
        self.n_quantiles = n_quantiles
        self.future_size = future_size
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, pred_len * n_quantiles)

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        _, state = self.lstm(x)
        state = state[0]  # LSTM hidden state; cell state is not the forecast summary.
        directions = 2 if self.lstm.bidirectional else 1
        h = state.reshape(self.lstm.num_layers, directions, x.size(0), -1)[-1]
        h = self.dropout(h.transpose(0, 1).reshape(x.size(0), -1))
        h = self.fc(h)
        return self._finish(h.view(h.size(0), self.pred_len, self.n_quantiles))


# ----------------------------
# TCN
# ----------------------------
class TCNProb(_ForecastModel):
    """Historical-only TCN using pytorch_tcn.TCN and its last encoded position."""

    def __init__(
        self,
        input_size: int,
        pred_len: int = 24,
        n_quantiles: int = 7,
        channels: tuple = (16, 32),
        kernel_size: int = 3,
        dropout: float = 0.2,
        dilation_reset: int = 16,
        norm: str = "batch_norm",
        future_size: int = 0,
        seq_len: int = 168,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size != 0:
            raise ValueError("Only TiDE and TSMixer-Ext may have future_size > 0")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd")
        self.pred_len = pred_len
        self.n_quantiles = n_quantiles
        self.future_size = future_size
        # pytorch_tcn.TCN expects (batch, input_size, seq_len)
        self.tcn = _optional('pytorch_tcn', 'TCN')(
            num_inputs=input_size,
            num_channels=list(channels),
            kernel_size=kernel_size,
            dropout=dropout,
            use_norm=norm,
            dilation_reset=dilation_reset
        )
        self.fc = nn.Linear(channels[-1], pred_len * n_quantiles)

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        x = x.transpose(1, 2)                   # (batch, input_size, seq_len)
        h = self.tcn(x)                          # (batch, channels[-1], seq_len)
        h = h[:, :, -1]                          # last time step: (batch, channels[-1])
        h = self.fc(h)                           # (batch, pred_len * n_quantiles)
        return self._finish(h.view(h.size(0), self.pred_len, self.n_quantiles))


# ----------------------------
# 1D CNN
# ----------------------------
class CNN1D(_ForecastModel):
    """Historical-only two-layer CNN with global average pooling and a quantile head."""

    def __init__(
        self,
        input_size: int,
        pred_len: int = 24,
        n_filters: int = 16,
        kernel_size: int = 3,
        n_quantiles: int = 7,
        dropout: float = 0.2,
        future_size: int = 0,
        seq_len: int = 168,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size != 0:
            raise ValueError("Only TiDE and TSMixer-Ext may have future_size > 0")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd")
        self.pred_len = pred_len
        self.n_quantiles = n_quantiles
        self.future_size = future_size
        self.conv1 = nn.Conv1d(input_size, n_filters, kernel_size,
                               padding=kernel_size // 2)
        self.bn1   = nn.BatchNorm1d(n_filters)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size,
                               padding=kernel_size // 2)
        self.bn2     = nn.BatchNorm1d(n_filters)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.pool    = nn.AdaptiveAvgPool1d(1)
        self.fc      = nn.Linear(n_filters, pred_len * n_quantiles)

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        x = x.transpose(1, 2)                         # (batch, input_size, seq_len)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(x).squeeze(-1)                  # (batch, n_filters)
        x = self.fc(x)
        return self._finish(x.view(x.size(0), self.pred_len, self.n_quantiles))


# ----------------------------
# iTransformer (thuml/Time-Series-Library)
# ----------------------------
class iTransformer(_ForecastModel):
    """TSLibiTransformer backbone with a learned multivariate-to-load quantile head.
    Uses historical features only. Retains the uploaded tslib_models.py dependency.
    This output head is a probabilistic adaptation, not the native point output."""

    def __init__(
        self,
        input_size: int,
        seq_len: int = 168,
        pred_len: int = 24,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        n_quantiles: int = 7,
        dropout: float = 0.2,
        future_size: int = 0,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size != 0:
            raise ValueError("Only TiDE and TSMixer-Ext may have future_size > 0")
        self.pred_len = pred_len
        self.future_size = future_size

        if n_heads < 1 or d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        configs = _TSLibConfigs(
            task_name="long_term_forecast", seq_len=seq_len, pred_len=pred_len,
            d_model=d_model, n_heads=n_heads, e_layers=num_layers, d_ff=d_model * 4,
            dropout=dropout, factor=1, embed="fixed", freq="h", activation="gelu",
        )
        self.backbone = _optional('tslib_models', 'TSLibiTransformer')(configs)
        self.fc = nn.Linear(input_size, n_quantiles)

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        native = self.backbone(x)                  # (batch, pred_len, input_size), x_mark_enc unused (None)
        return self._finish(self.fc(native))


# ----------------------------
# TSMixer (ditschuk/pytorch-tsmixer)
# ----------------------------
class TSMixer(_ForecastModel):
    """TSMixer-Ext using torchtsmixer.TSMixerExt; the only future-aware model.
    Input order: raw load, observed-only history (e.g. temperature), then
    historical values of the known-future features in EXACT future tensor order.
    The last future_size history channels form x_extra_hist. No static features
    are supplied, so the external API receives its required dummy zero column."""

    def __init__(
        self,
        input_size: int,
        seq_len: int = 168,
        pred_len: int = 24,
        num_layers: int = 2,
        hidden_size: int = 64,
        n_quantiles: int = 7,
        dropout: float = 0.2,
        future_size: int = 0,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size < 1:
            raise ValueError("TSMixer-Ext requires future_size >= 1")
        self.pred_len = pred_len
        self.future_size = future_size
        core_size = input_size - future_size
        if core_size <= 0:
            raise ValueError(f"input_size ({input_size}) must exceed future_size ({future_size})")
        if num_layers < 2:
            # torchtsmixer.TSMixerExt bug: with num_blocks=1, its mixer stack
            # (channels = [2*hidden] + [hidden]*(num_blocks-1)) ends up with
            # only one element, so zip(channels[:-1], channels[1:]) produces
            # ZERO mixer layers -- the concatenated hist+future features never
            # get projected back down from 2*hidden_channels to hidden_channels,
            # and the final fc_out layer (which expects hidden_channels) then
            # fails with a shape mismatch. Verified directly against the
            # installed torchtsmixer package, not a guess -- num_blocks=2 is
            # the minimum that actually works.
            raise ValueError(
                f"TSMixer (torchtsmixer.TSMixerExt) requires num_layers >= 2 "
                f"(got {num_layers}) -- num_layers=1 hits a shape-mismatch bug "
                f"in TSMixerExt's mixer stack construction, not a limit of this wrapper."
            )

        self.backbone = _optional('torchtsmixer', 'TSMixerExt')(
            sequence_length=seq_len,
            prediction_length=pred_len,
            input_channels=core_size,
            extra_channels=future_size,
            hidden_channels=hidden_size,
            ff_dim=hidden_size,         # TSMixerExt defaults this to a fixed 64 independent of
                                         # hidden_channels if left unset -- tying it to hidden_size
                                         # so that parameter actually controls the block's full
                                         # capacity, not just half of it
            static_channels=1,          # TSMixerExt requires > 0; we don't use static covariates, so a dummy zero column
            num_blocks=num_layers,
            dropout_rate=dropout,
            output_channels=n_quantiles,
        )

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        b = x.size(0)
        if self.future_size > 0:
            assert future_covariates is not None, "future_size > 0 requires future_covariates"
            x_hist = x[..., : -self.future_size]
            x_extra_hist = x[..., -self.future_size:]
            x_extra_future = future_covariates
        else:
            x_hist = x
            x_extra_hist = x.new_zeros(b, x.size(1), 0)
            x_extra_future = x.new_zeros(b, self.pred_len, 0)
        x_static = x.new_zeros(b, 1)
        return self._finish(self.backbone(x_hist=x_hist, x_extra_hist=x_extra_hist,
                              x_extra_future=x_extra_future, x_static=x_static))


# ----------------------------
# TiDE (thuml/Time-Series-Library)
# ----------------------------
class TiDE(_ForecastModel):
    """TSLibTiDE backbone with a learned multivariate-to-load quantile head.
    With future_size=0, retain the original wrapper call and state-dict layout.
    With future_size>0, the final history channels must be the historical values
    of the supplied future covariates, in matching order and scale. These enter
    the native covariate encoder together with the future horizon. Historical
    observed-only features (e.g. temperature) remain in x; no future values of
    them are required. All historical channels still enter the native backbone.

    The native TSLib Model must be registered as a module in TSLibTiDE (or be
    TSLibTiDE itself). The adapter retains its operations and replaces only the
    covariate ResBlock's input projections when their input width differs.
    The projection width is configured before constructing the optimizer.
    The native temporal decoder's one-dimensional LayerNorm is replaced by
    Identity when present: LayerNorm over one value yields only its bias and
    prevents the encoder/decoder from influencing the forecast. This correction
    applies only with future_size>0, preserving historical checkpoint behavior.
    """

    def __init__(
        self,
        input_size: int,
        seq_len: int = 168,
        pred_len: int = 24,
        hidden_size: int = 128,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        decoder_output_size: int = 16,
        n_quantiles: int = 7,
        dropout: float = 0.2,
        future_size: int = 0,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size >= input_size:
            raise ValueError("TiDE input_size must exceed future_size: keep load before the covariates")
        self.pred_len = pred_len
        self.future_size = future_size

        configs = _TSLibConfigs(
            task_name="long_term_forecast", seq_len=seq_len, pred_len=pred_len,
            label_len=0, d_model=hidden_size, e_layers=num_encoder_layers,
            d_layers=num_decoder_layers, d_ff=hidden_size, dropout=dropout,
            freq="h", c_out=decoder_output_size,
        )
        self.backbone = _optional('tslib_models', 'TSLibTiDE')(configs)
        self._covariate_backbone_path = None
        if future_size:
            self._configure_future_covariates()
        self.fc = nn.Linear(input_size, n_quantiles)

    def _configure_future_covariates(self):
        # Resolve by structure, not by a guessed wrapper attribute such as .model.
        candidates = [
            (name, module) for name, module in self.backbone.named_modules()
            if all(hasattr(module, attr) for attr in (
                'feature_encoder', 'temporalDecoder', 'residual_proj',
                'feature_dim', 'seq_len', 'pred_len', 'forecast'))
        ]
        if len(candidates) != 1:
            raise TypeError(
                "Future-aware TiDE requires exactly one registered native TSLib TiDE Model "
                "inside TSLibTiDE. The installed wrapper is incompatible; provide its "
                "tslib_models.py implementation to adapt it explicitly."
            )
        path, native = candidates[0]
        required = {'x_enc', 'x_mark_enc', 'x_dec', 'batch_y_mark'}
        if not required.issubset(inspect.signature(native.forward).parameters):
            raise TypeError("Native TiDE must expose the TSLib four-input forward interface")
        if native.seq_len != self.seq_len or native.pred_len != self.pred_len:
            raise ValueError("The native TiDE context/horizon does not match the wrapper")
        encoder = native.feature_encoder
        for name in ('fc1', 'fc3'):
            layer = getattr(encoder, name, None)
            if not isinstance(layer, nn.Linear) or layer.in_features != native.feature_dim:
                raise TypeError("Unsupported TiDE feature encoder; expected TSLib ResBlock fc1/fc3")
        for name in ('fc1', 'fc3'):
            layer = getattr(encoder, name)
            if layer.in_features != self.future_size:
                setattr(encoder, name, nn.Linear(
                    self.future_size, layer.out_features, bias=layer.bias is not None,
                    device=layer.weight.device, dtype=layer.weight.dtype,
                ))
        native.feature_dim = self.future_size
        terminal_norm = getattr(native.temporalDecoder, 'ln', None)
        norm_weight = getattr(terminal_norm, 'weight', None)
        if isinstance(norm_weight, torch.Tensor) and norm_weight.numel() == 1:
            native.temporalDecoder.ln = nn.Identity()
        # Store only the path: registering the native module twice duplicates
        # state-dict keys and would make checkpoint compatibility fragile.
        self._covariate_backbone_path = path

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        if self.future_size:
            core = self.backbone.get_submodule(self._covariate_backbone_path)
            native = core(
                x_enc=x,
                x_mark_enc=x[..., -self.future_size:],
                x_dec=None,
                batch_y_mark=future_covariates,
            )
        else:
            native = self.backbone(x)
        if native.ndim != 3 or tuple(native.shape) != (x.shape[0], self.pred_len, self.input_size):
            raise RuntimeError("TSLibTiDE must return (B, pred_len, input_size)")
        return self._finish(self.fc(native))


# ----------------------------
# TimeXer (thuml/Time-Series-Library)
# ----------------------------
class TimeXer(_ForecastModel):
    """TSLibTimeXer in MS mode: raw load is endogenous, all other channels are
    historical exogenous context. target_index defaults to zero and is moved
    to the last channel internally as the upstream MS implementation requires.
    A conditional readout adds quantile corrections to the target forecast;
    history summaries and horizon embeddings allow widths to vary beyond
    merely being an affine function of the native point forecast. No future
    exogenous values are supplied. Requires the existing tslib_models.py."""

    def __init__(
        self,
        input_size: int,
        seq_len: int = 168,
        pred_len: int = 24,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        patch_len: int = 24,
        n_quantiles: int = 7,
        dropout: float = 0.2,
        future_size: int = 0,
        target_index: int = 0,
    ):
        super().__init__()
        self._setup(input_size, seq_len, pred_len, n_quantiles, future_size)
        if future_size != 0:
            raise ValueError("Only TiDE and TSMixer-Ext may have future_size > 0")
        self.pred_len = pred_len
        self.future_size = future_size

        if input_size < 2 or not 0 <= target_index < input_size:
            raise ValueError("TimeXer requires raw load plus historical covariates and a valid target_index")
        self.target_index = target_index
        self.channel_order = tuple(i for i in range(input_size) if i != target_index) + (target_index,)
        if patch_len < 1 or seq_len % patch_len != 0:
            # EnEmbedding patches via tensor.unfold(step=patch_len) -- a
            # remainder is silently DROPPED (last partial patch discarded),
            # not padded, so seq_len must divide evenly or you're quietly
            # losing part of your lookback window.
            raise ValueError(
                f"TimeXer requires seq_len ({seq_len}) to be evenly divisible by "
                f"patch_len ({patch_len}) -- otherwise unfold() silently drops the remainder."
            )

        if n_heads < 1 or d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        configs = _TSLibConfigs(
            task_name="long_term_forecast", features="MS", seq_len=seq_len, pred_len=pred_len,
            use_norm=True, patch_len=patch_len, enc_in=input_size, d_model=d_model,
            n_heads=n_heads, e_layers=num_layers, d_ff=d_model * 4, dropout=dropout,
            factor=1, embed="fixed", freq="h", activation="gelu",
        )
        self.backbone = _optional('tslib_models', 'TSLibTimeXer')(configs)
        self.history_summary = nn.Sequential(
            nn.Linear(3 * input_size, d_model), nn.GELU(), nn.Dropout(dropout))
        self.horizon_embedding = nn.Embedding(pred_len, d_model)
        self.fc = nn.Sequential(nn.Linear(1 + 2 * d_model, d_model), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d_model, n_quantiles))

    def forward(self, x: torch.Tensor, future_covariates: torch.Tensor = None) -> torch.Tensor:
        self._check(x, future_covariates)
        native = self.backbone(x[..., self.channel_order])
        if tuple(native.shape) != (x.size(0), self.pred_len, 1):
            raise RuntimeError("TSLibTimeXer must support features=MS and return (B,H,1)")
        summary = self.history_summary(torch.cat(
            (x.mean(1), x.std(1, unbiased=False), x[:, -1]), dim=-1))
        summary = summary[:, None].expand(-1, self.pred_len, -1)
        horizon = self.horizon_embedding.weight[None].expand(x.size(0), -1, -1)
        correction = self.fc(torch.cat((native, summary, horizon), dim=-1))
        # A common translation preserves ordering when the optional head is used.
        return native + self._finish(correction)


_MODEL_CLASSES = {
    'GRU': GRU, 'BiGRU': GRU, 'LSTM': LSTM, 'BiLSTM': LSTM,
    'TCN': TCNProb, 'CNN': CNN1D, 'iTransformer': iTransformer,
    'TiDE': TiDE, 'TimeXer': TimeXer, 'TSMixer-Ext': TSMixer,
}
_ALIASES = {'TSMixer': 'TSMixer-Ext', 'TSMixerExt': 'TSMixer-Ext', 'CNN1D': 'CNN', 'TCNProb': 'TCN'}


def get_model(model_type, input_size=10, seq_len=168, output_size=None, *,
              hidden_size=32, num_layers=2, dropout=0.2, future_size=0,
              n_quantiles=None, quantiles=DEFAULT_QUANTILES,
              enforce_non_crossing=False, **kwargs):
    """Build a model and capture ALL resolved constructor values in its checkpoint.

    output_size and pred_len are horizon aliases. hidden_size controls RNN,
    TiDE and TSMixer widths; iTransformer/TimeXer use d_model (default 64),
    TCN uses channels (default (16,32)), and CNN uses n_filters (default 16).
    num_layers controls RNN/Transformer/mixer depth, and both TiDE depths
    unless num_encoder_layers / num_decoder_layers explicitly override it.
    Architecture-specific kwargs are validated; frequency options are invalid.
    """
    name = _ALIASES.get(model_type, model_type)
    if name not in _MODEL_CLASSES:
        raise ValueError(f"Unknown model {model_type!r}; choose {tuple(_MODEL_CLASSES)}")
    alternate = kwargs.pop('pred_len', None)
    if output_size is not None and alternate is not None and output_size != alternate:
        raise ValueError('output_size and pred_len disagree')
    horizon = output_size if output_size is not None else alternate if alternate is not None else 24
    q = _levels(quantiles, len(quantiles) if n_quantiles is None else n_quantiles)
    if not 0 <= dropout < 1:
        raise ValueError('dropout must be in [0,1)')
    if hidden_size < 1 or int(hidden_size) != hidden_size or num_layers < 1 or int(num_layers) != num_layers:
        raise ValueError('hidden_size and num_layers must be positive integers')
    if name not in {'TSMixer-Ext', 'TiDE'} and future_size != 0:
        raise ValueError(f'{name} is historical-only; omit future_size or set it to 0')
    cfg = dict(input_size=input_size, seq_len=seq_len, pred_len=horizon,
               n_quantiles=len(q), dropout=dropout, future_size=future_size)
    if name in ('GRU','BiGRU','LSTM','BiLSTM'):
        cfg.update(hidden_size=hidden_size,num_layers=num_layers,bidirectional=name.startswith('Bi'))
        if 'bidirectional' in kwargs and kwargs['bidirectional'] != cfg['bidirectional']:
            raise ValueError('Use the model name GRU/BiGRU or LSTM/BiLSTM to choose directions')
    elif name == 'TiDE':
        cfg.update(hidden_size=hidden_size,num_encoder_layers=num_layers,num_decoder_layers=num_layers)
    elif name == 'TSMixer-Ext':
        cfg.update(hidden_size=hidden_size,num_layers=num_layers)
    elif name in ('iTransformer','TimeXer'):
        cfg.update(num_layers=num_layers)
    cfg.update(kwargs)
    cls = _MODEL_CLASSES[name]
    bound = inspect.signature(cls).bind(**cfg)  # Unknown model options fail explicitly.
    bound.apply_defaults()
    cfg = dict(bound.arguments)
    model = cls(**cfg)
    model.quantiles = q
    model.enforce_non_crossing = bool(enforce_non_crossing)
    model.model_name = name
    # Future changes to constructor defaults cannot silently rebuild another architecture.
    model.factory_config = dict(model_type=name, quantiles=q,
                                enforce_non_crossing=bool(enforce_non_crossing), **cfg)
    return model


class QuantileLoss(nn.Module):
    """Equal-weight pinball loss; argument order is (y_true, y_pred)."""
    def __init__(self, quantiles=DEFAULT_QUANTILES):
        super().__init__()
        levels = _levels(quantiles,len(quantiles))
        self.register_buffer('q',torch.tensor(levels,dtype=torch.float32))

    def forward(self,y_true,y_pred):
        if y_true.ndim == y_pred.ndim and y_true.shape[-1] == 1:
            y_true = y_true.squeeze(-1)
        if y_pred.shape[:-1] != y_true.shape or y_pred.shape[-1] != len(self.q):
            raise ValueError('Expected targets (B,H) and predictions (B,H,Q)')
        error = y_true.unsqueeze(-1) - y_pred
        q = self.q.to(device=y_pred.device,dtype=y_pred.dtype)
        return torch.maximum(q*error,(q-1)*error).mean()


def _run_batch(model,batch,device):
    """Route future values to TiDE/TSMixer-Ext when future_size is positive."""
    if isinstance(batch,dict):
        if {'center_frequencies','time_features'} & batch.keys():
            raise ValueError('Decomposition metadata/time-feature overrides are not baseline inputs')
        x,y = batch['x'],batch['y']
        future = batch.get('future_covariates')
    elif isinstance(batch,(tuple,list)) and len(batch)==3:
        x,future,y = batch
    elif isinstance(batch,(tuple,list)) and len(batch)==2:
        x,y = batch
        future = None
    else:
        raise ValueError('Batch must be (x,y), (x,future,y), or {x,y,future_covariates}')
    x,y = x.to(device=device,dtype=torch.float32),y.to(device=device,dtype=torch.float32)
    if getattr(model,'future_size',0):
        if not isinstance(model,(TSMixer, TiDE)):
            raise ValueError('Only TiDE and TSMixer-Ext may consume future covariates')
        if future is None:
            raise ValueError('This model requires future covariates in each batch (future_size > 0)')
        pred = model(x,future_covariates=future.to(device=device,dtype=x.dtype))
    else:
        pred = model(x)  # Deliberately do not inspect/transfer future values.
    if y.ndim==3 and y.shape[-1]==1:
        y = y.squeeze(-1)
    if y.ndim!=2 or pred.ndim!=3 or tuple(pred.shape[:2])!=tuple(y.shape):
        raise ValueError('Expected target=(B,H) or (B,H,1), prediction=(B,H,Q)')
    return pred,y


def train_model(model,train_loader,val_loader,*,epochs=200,lr=1e-4,
                weight_decay=.01,es_patience=12,es_min_delta=0.,
                scheduler_patience=3,scheduler_factor=.5,min_lr=1e-6,
                gradient_clip_val=1.,quantiles=None,device=None,
                checkpoint_path=None,verbose=True):
    """Model-instance training API and verbose format matching frequency_models.

    Returns (model,train_losses,val_losses,best_loss), restoring a deep copy of
    the best validation state. Best-epoch numbering starts at 1. Epoch loss is
    weighted by target count, including partial final batches. Seed management
    belongs to the caller. Checkpoints are inference bundles, not resumable
    optimizer/RNG snapshots. Use this module's get_model for saved runs.
    """
    if not isinstance(model,nn.Module):
        raise TypeError('Pass a model instance from models.get_model, not a model name')
    if int(epochs)!=epochs or epochs<1 or not math.isfinite(lr) or lr<=0 or not math.isfinite(weight_decay) or weight_decay<0 or not math.isfinite(es_min_delta) or es_min_delta<0:
        raise ValueError('Invalid training hyperparameters')
    if int(scheduler_patience)!=scheduler_patience or scheduler_patience<0 or not 0<scheduler_factor<1 or not 0<=min_lr<=lr:
        raise ValueError('Invalid scheduler parameters')
    if es_patience is not None and (int(es_patience)!=es_patience or es_patience<=scheduler_patience):
        raise ValueError('es_patience must exceed scheduler_patience to allow LR refinement')
    if gradient_clip_val is not None and (not math.isfinite(gradient_clip_val) or gradient_clip_val<0):
        raise ValueError('gradient_clip_val must be nonnegative or None')
    if checkpoint_path is not None and not getattr(model,'factory_config',None):
        raise ValueError('Construct models with get_model to save reloadable checkpoints')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = model.to(device)
    declared = tuple(getattr(model,'quantiles',DEFAULT_QUANTILES))
    levels = declared if quantiles is None else tuple(quantiles)
    if levels != declared:
        raise ValueError('Training quantiles must match model quantiles')
    criterion = QuantileLoss(levels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,mode='min',factor=scheduler_factor,patience=scheduler_patience,
        threshold=es_min_delta,threshold_mode='abs',min_lr=min_lr)
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True,exist_ok=True)
    train_losses,val_losses,history = [],[],[]
    best,best_state,best_epoch,bad_epochs = float('inf'),None,0,0
    if verbose:
        route = 'future covariates enabled' if model.future_size else 'history only; future tensors in shared batches are ignored'
        print(f'{getattr(model,"model_name",type(model).__name__)}: {route}')
    for epoch in range(int(epochs)):
        epoch_lr = optimizer.param_groups[0]['lr']
        epoch_losses = []
        for loader,training in ((train_loader,True),(val_loader,False)):
            model.train(training)
            total,count = 0.,0
            with torch.set_grad_enabled(training):
                for batch in loader:
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    pred,y = _run_batch(model,batch,device)
                    loss = criterion(y,pred)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss at epoch {epoch+1}')
                    if training:
                        loss.backward()
                        if gradient_clip_val is not None and gradient_clip_val>0:
                            nn.utils.clip_grad_norm_(model.parameters(),gradient_clip_val,error_if_nonfinite=True)
                        optimizer.step()
                    total += loss.detach().item()*y.numel()
                    count += y.numel()
            if not count:
                raise ValueError('Training and validation loaders must be nonempty')
            epoch_losses.append(total/count)
        train_loss,val_loss = epoch_losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        history.append(dict(epoch=epoch+1,train_loss=train_loss,val_loss=val_loss,
                            lr=epoch_lr,next_lr=optimizer.param_groups[0]['lr']))
        if val_loss < best-es_min_delta:
            best,best_epoch,bad_epochs = val_loss,epoch+1,0
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path is not None:
                torch.save(dict(schema_version='raw_baselines_v1',model_config=model.factory_config,
                                state_dict=best_state,best_epoch=best_epoch,best_loss=best,
                                quantiles=levels,objective='equal_weight_ql',
                                training_history=copy.deepcopy(history)),checkpoint_path)
        else:
            bad_epochs += 1
        if verbose:
            print(f'Epoch {epoch+1}: train={train_loss:.6f} val={val_loss:.6f} lr={epoch_lr:.3g}')
        if es_patience is not None and bad_epochs>=es_patience:
            break
    model.load_state_dict(best_state,strict=True)
    model.eval()
    model.training_history,model.best_epoch,model.best_loss = history,best_epoch,best
    if verbose:
        print(f'Best epoch {best_epoch}: {best:.6f}')
    return model,train_losses,val_losses,best


def load_checkpoint(path,device='cpu'):
    """Reload architecture, quantiles and selected weights using weights_only=True."""
    bundle = torch.load(path,map_location=device,weights_only=True)
    if not isinstance(bundle,dict) or bundle.get('schema_version') != 'raw_baselines_v1':
        raise ValueError('Expected a checkpoint created by this models.train_model')
    model = get_model(**bundle['model_config']).to(device)
    model.load_state_dict(bundle['state_dict'],strict=True)
    model.eval()
    model.best_epoch,model.best_loss = bundle['best_epoch'],bundle['best_loss']
    model.training_history = bundle.get('training_history',[])
    return model


@torch.inference_mode()
def predict_model(model,loader,*,device=None,scaler=None):
    """Return numpy predictions (N,H,Q) and truths (N,H), optionally inverse-scaled.

    For timestamp-aligned evaluation/CQR use shuffle=False and drop_last=False.
    scaler must be the training-fitted SINGLE load scaler. No modes are summed.
    The model must already be on the requested device. This function restores
    its previous train/eval state after inference.
    """
    import numpy as np
    device = torch.device(device or next(model.parameters()).device)
    was_training = model.training
    predictions,targets = [],[]
    model.eval()
    try:
        for batch in loader:
            pred,y = _run_batch(model,batch,device)
            predictions.append(pred.cpu().numpy())
            targets.append(y.cpu().numpy())
    finally:
        model.train(was_training)
    if not predictions:
        raise ValueError('Inference loader is empty')
    p,y = np.concatenate(predictions),np.concatenate(targets)
    if scaler is not None:
        if getattr(scaler,'n_features_in_',1)!=1:
            raise ValueError('Use the training-fitted single-load scaler')
        p = scaler.inverse_transform(p.reshape(-1,1)).reshape(p.shape)
        y = scaler.inverse_transform(y.reshape(-1,1)).reshape(y.shape)
    return p,y


train_baseline_model = train_model
load_model_checkpoint = load_checkpoint
TSMixerExt = TSMixer

__all__ = ['DEFAULT_QUANTILES','GRU','LSTM','TCNProb','CNN1D','iTransformer',
           'TSMixer','TSMixerExt','TiDE','TimeXer','get_model','QuantileLoss',
           'train_model','train_baseline_model','load_checkpoint',
           'load_model_checkpoint','predict_model']
