"""
tslib_models.py
================
Vendored model code from thuml/Time-Series-Library (MIT License,
Copyright (c) 2021 THUML @ Tsinghua University):
  https://github.com/thuml/Time-Series-Library/blob/main/models/TiDE.py
  https://github.com/thuml/Time-Series-Library/blob/main/models/iTransformer.py
  https://github.com/thuml/Time-Series-Library/blob/main/models/TimeXer.py
  https://github.com/thuml/Time-Series-Library/blob/main/layers/Embed.py
  https://github.com/thuml/Time-Series-Library/blob/main/layers/SelfAttention_Family.py
  https://github.com/thuml/Time-Series-Library/blob/main/layers/Transformer_EncDec.py
  https://github.com/thuml/Time-Series-Library/blob/main/utils/masking.py

Why vendored rather than pip-installed: Time-Series-Library is a research
codebase, not a packaged library -- there's no `pip install` for it, and
its files import each other via absolute paths (`from layers.Embed import
...`) that assume you're running from inside a clone of the whole repo.
Vendoring is the standard way to reuse a specific model definition from a
repo like this without dragging in the entire project.

What's trimmed vs. the original files, and why: `iTransformer.py`'s
forecast/long-context path only ever uses `FullAttention`, `AttentionLayer`,
`Encoder`, and `EncoderLayer` -- so only those are vendored here (renamed
with a `_TSLib` prefix to make the provenance obvious at every call site).
Dropped: `ProbAttention`/`ReformerLayer`/`TwoStageAttentionLayer` (pull in
`reformer_pytorch`/`einops`, and are never reached by iTransformer's own
forward path anyway), and TiDE's/iTransformer's imputation/anomaly-
detection/classification task branches (this project only ever calls the
forecast path). The forecasting math itself -- every line actually
executed for `task_name='long_term_forecast'` -- is unchanged from source.
TimeXer.py is vendored whole (both its 'M' full-multivariate and
'MS'/'S' single-target-plus-exogenous forward paths) since it's small and
reuses `FullAttention`/`AttentionLayer`/`DataEmbedding_inverted` already
vendored for iTransformer -- see models.py's TimeXer wrapper docstring for
which path this project actually calls and why.

Both vendored Model classes take a `configs` namespace, matching the
original library's own construction convention -- models.py builds a
minimal one internally so callers keep using get_model()'s plain kwargs.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# from utils/masking.py
# =============================================================================
class _TSLibTriangularCausalMask:
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


# =============================================================================
# from layers/SelfAttention_Family.py -- FullAttention + AttentionLayer only
# (the only two classes iTransformer.py's forecast path actually uses)
# =============================================================================
class _TSLibFullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / math.sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = _TSLibTriangularCausalMask(B, L, device=queries.device)
            scores.masked_fill_(attn_mask.mask, -torch.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        return V.contiguous(), None


class _TSLibAttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(queries, keys, values, attn_mask, tau=tau, delta=delta)
        out = out.view(B, L, -1)
        return self.out_projection(out), attn


# =============================================================================
# from layers/Transformer_EncDec.py -- EncoderLayer + Encoder only
# =============================================================================
class _TSLibEncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=delta)
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn


class _TSLibEncoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns


# =============================================================================
# from layers/Embed.py -- DataEmbedding_inverted only
# =============================================================================
class _TSLibDataEmbeddingInverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super().__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        return self.dropout(x)


# =============================================================================
# from models/iTransformer.py -- forecast path only
# =============================================================================
class TSLibiTransformer(nn.Module):
    """Paper: https://arxiv.org/abs/2310.06625 -- forecast-only trim of
    thuml/Time-Series-Library's models/iTransformer.py Model class."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.enc_embedding = _TSLibDataEmbeddingInverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.encoder = _TSLibEncoder(
            [
                _TSLibEncoderLayer(
                    _TSLibAttentionLayer(
                        _TSLibFullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                             output_attention=False),
                        configs.d_model, configs.n_heads,
                    ),
                    configs.d_model, configs.d_ff,
                    dropout=configs.dropout, activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]   # [B, pred_len, N]


# =============================================================================
# from models/TiDE.py -- forecast path only
# =============================================================================
class _TSLibLayerNorm(nn.Module):
    """LayerNorm but with an optional bias (PyTorch doesn't support bias=False directly)."""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class _TSLibResBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=bias)
        self.fc3 = nn.Linear(input_dim, output_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.ln = _TSLibLayerNorm(output_dim, bias=bias)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = out + self.fc3(x)
        out = self.ln(out)
        return out


class TSLibTiDE(nn.Module):
    """Paper: https://arxiv.org/pdf/2304.08424.pdf -- forecast-only trim of
    thuml/Time-Series-Library's models/TiDE.py Model class. Note this
    implementation is channel-independent: every input channel gets its
    own full encode/decode pass (sharing only the time-feature encoder),
    and results are stacked -- see models.py's wrapper for how the
    resulting (B, pred_len, input_size) gets projected down to quantiles."""

    def __init__(self, configs, bias=True, feature_encode_dim=2):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.hidden_dim = configs.d_model
        self.res_hidden = configs.d_model
        self.encoder_num = configs.e_layers
        self.decoder_num = configs.d_layers
        self.freq = configs.freq
        self.feature_encode_dim = feature_encode_dim
        self.decode_dim = configs.c_out
        self.temporalDecoderHidden = configs.d_ff
        dropout = configs.dropout

        freq_map = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}
        self.feature_dim = freq_map[self.freq]

        flatten_dim = self.seq_len + (self.seq_len + self.pred_len) * self.feature_encode_dim
        self.feature_encoder = _TSLibResBlock(self.feature_dim, self.res_hidden, self.feature_encode_dim, dropout, bias)
        self.encoders = nn.Sequential(
            _TSLibResBlock(flatten_dim, self.res_hidden, self.hidden_dim, dropout, bias),
            *([_TSLibResBlock(self.hidden_dim, self.res_hidden, self.hidden_dim, dropout, bias)] * (self.encoder_num - 1)),
        )

        self.decoders = nn.Sequential(
            *([_TSLibResBlock(self.hidden_dim, self.res_hidden, self.hidden_dim, dropout, bias)] * (self.decoder_num - 1)),
            _TSLibResBlock(self.hidden_dim, self.res_hidden, self.decode_dim * self.pred_len, dropout, bias),
        )
        self.temporalDecoder = _TSLibResBlock(
            self.decode_dim + self.feature_encode_dim, self.temporalDecoderHidden, 1, dropout, bias
        )
        self.residual_proj = nn.Linear(self.seq_len, self.pred_len, bias=bias)

    def forecast(self, x_enc, x_mark_enc, x_dec, batch_y_mark):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        feature = self.feature_encoder(batch_y_mark)
        hidden = self.encoders(torch.cat([x_enc, feature.reshape(feature.shape[0], -1)], dim=-1))
        decoded = self.decoders(hidden).reshape(hidden.shape[0], self.pred_len, self.decode_dim)
        dec_out = self.temporalDecoder(
            torch.cat([feature[:, self.seq_len:], decoded], dim=-1)
        ).squeeze(-1) + self.residual_proj(x_enc)

        dec_out = dec_out * (stdev[:, 0].unsqueeze(1).repeat(1, self.pred_len))
        dec_out = dec_out + (means[:, 0].unsqueeze(1).repeat(1, self.pred_len))
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, batch_y_mark=None, mask=None):
        """x_mark_enc is unused by TiDE.py's own forecast() (a vestigial
        parameter in the original source, kept here for signature
        fidelity) -- batch_y_mark is what actually carries time features,
        auto-zero-filled below if not supplied."""
        if batch_y_mark is None:
            batch_y_mark = torch.zeros(
                (x_enc.shape[0], self.seq_len + self.pred_len, self.feature_dim)
            ).to(x_enc.device).detach()
        else:
            batch_y_mark = torch.cat([x_mark_enc, batch_y_mark[:, -self.pred_len:, :]], dim=1)

        dec_out = torch.stack(
            [self.forecast(x_enc[:, :, feature], x_mark_enc, x_dec, batch_y_mark) for feature in range(x_enc.shape[-1])],
            dim=-1,
        )
        return dec_out   # [B, pred_len, D]


# =============================================================================
# from layers/Embed.py -- PositionalEmbedding (TimeXer's remaining dependency
# beyond what iTransformer already needed above)
# =============================================================================
class _TSLibPositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


# =============================================================================
# from models/TimeXer.py -- vendored whole (both 'M' and 'MS'/'S' forward
# paths); reuses _TSLibFullAttention/_TSLibAttentionLayer/
# _TSLibDataEmbeddingInverted already vendored above for iTransformer.
# =============================================================================
class _TSLibFlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class _TSLibEnEmbedding(nn.Module):
    def __init__(self, n_vars, d_model, patch_len, dropout):
        super().__init__()
        self.patch_len = patch_len

        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.position_embedding = _TSLibPositionalEmbedding(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        n_vars = x.shape[1]
        glb = self.glb_token.repeat((x.shape[0], 1, 1, 1))

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x) + self.position_embedding(x)
        x = torch.reshape(x, (-1, n_vars, x.shape[-2], x.shape[-1]))
        x = torch.cat([x, glb], dim=2)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        return self.dropout(x), n_vars


class _TSLibTimeXerEncoderLayer(nn.Module):
    """Distinct from _TSLibEncoderLayer above (iTransformer's, self-attention
    only) -- TimeXer's encoder layer does self-attention over the target's
    own patches PLUS cross-attention from a global summary token into the
    exogenous variate embeddings."""

    def __init__(self, self_attention, cross_attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        B, L, D = cross.shape
        x = x + self.dropout(self.self_attention(x, x, x, attn_mask=x_mask, tau=tau, delta=None)[0])
        x = self.norm1(x)

        x_glb_ori = x[:, -1, :].unsqueeze(1)
        x_glb = torch.reshape(x_glb_ori, (B, -1, D))
        x_glb_attn = self.dropout(
            self.cross_attention(x_glb, cross, cross, attn_mask=cross_mask, tau=tau, delta=delta)[0]
        )
        x_glb_attn = torch.reshape(
            x_glb_attn, (x_glb_attn.shape[0] * x_glb_attn.shape[1], x_glb_attn.shape[2])
        ).unsqueeze(1)
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        y = x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class _TSLibTimeXerEncoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)
        if self.norm is not None:
            x = self.norm(x)
        if self.projection is not None:
            x = self.projection(x)
        return x


class TSLibTimeXer(nn.Module):
    """Paper: https://arxiv.org/abs/2402.19072 -- vendored whole from
    thuml/Time-Series-Library's models/TimeXer.py Model class.

    Two forward paths, selected by configs.features:
      'M'  (forecast_multi): every input channel is patch-embedded AND
           inverted-variate-embedded; patches cross-attend to ALL channels'
           variate tokens. Native output covers every channel.
      'MS' or 'S' (forecast): only the LAST input channel is patch-embedded
           (the "endogenous" target); every OTHER channel is inverted-
           variate-embedded as pure exogenous context; the target's patches
           cross-attend to those exogenous tokens. Native output is
           single-channel.
    See models.py's TimeXer wrapper for which path this project uses.
    """

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.features = configs.features
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.patch_len = configs.patch_len
        self.patch_num = int(configs.seq_len // configs.patch_len)
        self.n_vars = 1 if configs.features == "MS" else configs.enc_in

        self.en_embedding = _TSLibEnEmbedding(self.n_vars, configs.d_model, self.patch_len, configs.dropout)
        self.ex_embedding = _TSLibDataEmbeddingInverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )

        self.encoder = _TSLibTimeXerEncoder(
            [
                _TSLibTimeXerEncoderLayer(
                    _TSLibAttentionLayer(
                        _TSLibFullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                             output_attention=False),
                        configs.d_model, configs.n_heads,
                    ),
                    _TSLibAttentionLayer(
                        _TSLibFullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                             output_attention=False),
                        configs.d_model, configs.n_heads,
                    ),
                    configs.d_model, configs.d_ff,
                    dropout=configs.dropout, activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        self.head_nf = configs.d_model * (self.patch_num + 1)
        self.head = _TSLibFlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """'MS'/'S' path: last channel is the sole endogenous target."""
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        en_embed, n_vars = self.en_embedding(x_enc[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forecast_multi(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """'M' path: every channel is both patch-embedded and variate-embedded."""
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.features == "M":
            dec_out = self.forecast_multi(x_enc, x_mark_enc, x_dec, x_mark_dec)
        else:
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
