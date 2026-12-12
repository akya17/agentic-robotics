"""Task 3 - the Action Chunking Transformer (ACT).

ACT is a conditional variational autoencoder (CVAE) whose decoder is a
transformer. It predicts a **chunk** of the next ``K`` actions at once::

    training:   CVAE encoder([CLS], state, a_t ... a_{t+K-1})  ->  mu, log_var
                z = mu + exp(log_var / 2) * eps                  (reparameterisation)
    inference:  z = 0                                            (mean of the prior)

    memory  = transformer encoder ([latent token, state token, LiDAR tokens, image tokens])
    actions = linear (transformer decoder (K query embeddings, memory ))      (B, K, 2)

The latent ``z`` lets the model represent demonstrations that differ for the
same observation (pass an obstacle left or right) instead of averaging them.

Everything here works in the **normalised** units of your Task 2
:class:`~magni_il.dataset.normalization.Preprocessor`: inputs are the ``"act"``
batch tensors and the predicted actions are normalised actions. Converting raw
sensor data and actions is the job of :mod:`magni_il.policies.act.policy`.

From ``layers.py``: your :func:`build_image_backbone`, and the provided
:func:`sinusoidal_2d` and :func:`conv1d_output_length`. Use ``torch.nn``
building blocks (``nn.TransformerEncoder``, ``nn.TransformerDecoder``, ...).
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import torch
from torch import nn

from ...config import ACTModelConfig
from .layers import build_image_backbone, conv1d_output_length, sinusoidal_2d


class ACTOutput(NamedTuple):
    actions: torch.Tensor  # (B, K, action_dim) normalised actions
    mu: torch.Tensor | None  # (B, latent_dim) posterior mean, None at inference (z = 0)
    log_var: torch.Tensor | None  # (B, latent_dim) posterior log-variance, None at inference


class LidarEncoder(nn.Module):
    """Normalised LiDAR ``(B, N)`` -> tokens ``(B, L, d_model)``.

    Build a sequence of 1D convolutional layers to extract features from the LiDAR input, progressively increasing the number of channels according to channels.
    Use GELU activations between convolutional layers.
    Account for whether the scan is circular when handling its boundaries.
    Project the resulting features to d_model to obtain the output tokens.
    Each token should represent a local region of the LiDAR scan, preserving spatial information so that the decoder can distinguish the locations of obstacles.
    Set num_tokens to the number of tokens produced by the encoder.
    """

    def __init__(self, num_beams: int, d_model: int, channels: Sequence[int] = (32, 64, 128),
                 circular: bool = True) -> None:
        super().__init__()
        self.num_tokens = conv1d_output_length(num_beams, len(channels))
        layers = []
        width = num_beams
        in_channels = 1
        for out_channels in channels:
            padding_mode = "zeros"
            if circular:
                # With a single remaining beam, wrapping repeats that beam.
                padding_mode = "circular" if width >= 2 else "replicate"
            layers.append(nn.Conv1d(in_channels, out_channels, 5, stride=2, padding=2,
                                    padding_mode=padding_mode))
            layers.append(nn.GELU())
            in_channels = out_channels
            width = (width + 1) // 2
        self.features = nn.Sequential(*layers)
        self.projection = nn.Linear(in_channels, d_model)
        self.positions = nn.Embedding(self.num_tokens, d_model)

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        features = self.features(lidar.unsqueeze(1)).transpose(1, 2)
        return self.projection(features) + self.positions.weight


class ImageEncoder(nn.Module):
    """Preprocessed image ``(B, 3, H, W)`` -> tokens ``(B, P, d_model)``.

    Use build_image_backbone(cfg.backbone, image_size) to extract spatial features from the input images.
    Project the resulting feature maps to d_model dimensions.
    Convert each spatial position into one token, preserving the spatial ordering of the feature map.
    Add a fixed 2D positional encoding to the tokens so that spatial information is retained.
    Set num_tokens to the total number of spatial tokens produced by the backbone.
    """

    def __init__(self, cfg: ACTModelConfig, image_size: Sequence[int]) -> None:
        super().__init__()
        self.backbone, channels, (h, w) = build_image_backbone(cfg.backbone, image_size)
        self.num_tokens = h * w
        self.projection = nn.Conv2d(channels, cfg.d_model, kernel_size=1)
        # Generate complete row/column sine-cosine pairs, then fit the model width.
        position_width = 4 * ((cfg.d_model + 3) // 4)
        positions = sinusoidal_2d(h, w, position_width)[:, :cfg.d_model]
        self.register_buffer("positions", positions)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feature_map = self.projection(self.backbone(image))
        tokens = feature_map.flatten(2).transpose(1, 2)
        return tokens + self.positions


class ACTModel(nn.Module):
    """ACT for the Magni: image + LiDAR + measured velocity -> chunk of ``K`` actions.

    Parameters:
        cfg: Model architecture configuration (see configs/act.yaml, section model).
        chunk_size: Number of actions predicted per sequence (must be at least 1).
        image_size: Height and width of the preprocessed input image, (H, W).
        lidar_beams: Number of LiDAR beams after preprocessing.
        lidar_circular: Whether the LiDAR scan covers 360°.
        state_dim, action_dim: Dimensions of the robot state and action, respectively (both 2, representing [v, w]).
        
    Implementation guidelines:
        Store the constructor arguments as instance attributes using the same names. Keep image_size as a tuple and store cfg as self.cfg.
        Build a multimodal architecture that combines the latent variable, robot state, LiDAR, and image features using transformer-based encoders.
        Use learned embeddings to distinguish the different input modalities and, where appropriate, their positions.
        Use a transformer decoder with chunk_size learned queries to predict a sequence of actions.
        During training, use an additional transformer encoder to obtain the latent distribution parameters (mu and log_var) from the robot state and action sequence. Ensure padded actions are properly handled.
        The architecture should follow the dimensions and layer counts specified in cfg.
        You are free to choose other architectural details, such as pre-normalization or post-normalization.
    """

    def __init__(self, cfg: ACTModelConfig, *, chunk_size: int, image_size: Sequence[int], lidar_beams: int,
                 lidar_circular: bool = True, state_dim: int = 2, action_dim: int = 2) -> None:
        super().__init__()
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least one")
        cfg.validate()
        self.cfg = cfg
        self.chunk_size = chunk_size
        self.image_size = tuple(image_size)
        self.lidar_beams = lidar_beams
        self.lidar_circular = lidar_circular
        self.state_dim = state_dim
        self.action_dim = action_dim

        width = cfg.d_model
        self.image_encoder = ImageEncoder(cfg, self.image_size)
        self.lidar_encoder = LidarEncoder(lidar_beams, width, cfg.lidar_channels, lidar_circular)
        self.state_projection = nn.Linear(state_dim, width)
        self.latent_projection = nn.Linear(cfg.latent_dim, width)
        self.modality_embeddings = nn.Embedding(4, width)

        transformer_options = dict(d_model=width, nhead=cfg.nhead, dim_feedforward=cfg.ff_dim,
                                   dropout=cfg.dropout, activation="gelu", batch_first=True)
        self.memory_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**transformer_options), cfg.enc_layers)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**transformer_options), cfg.dec_layers)
        self.action_queries = nn.Embedding(chunk_size, width)
        self.action_head = nn.Linear(width, action_dim)

        self.summary_token = nn.Embedding(1, width)
        self.action_projection = nn.Linear(action_dim, width)
        self.posterior_positions = nn.Embedding(chunk_size + 2, width)
        self.posterior_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**transformer_options), cfg.cvae_layers)
        self.posterior_head = nn.Linear(width, 2 * cfg.latent_dim)

    def encode_posterior(self, state: torch.Tensor, actions: torch.Tensor,
                         action_is_pad: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """CVAE encoder: ``state (B, 2)``, ``actions (B, K, 2)`` -> ``(mu, log_var)``, each ``(B, latent_dim)``.

        Positions with ``action_is_pad`` ``True`` (``(B, K)`` bool, ``None`` = no
        padding) must not influence the result.
        """
        padding = None
        if action_is_pad is not None:
            actions = actions.masked_fill(action_is_pad.unsqueeze(-1), 0)
            # The summary and measured state are always present.
            prefix = action_is_pad.new_zeros((state.shape[0], 2))
            padding = torch.cat((prefix, action_is_pad), dim=1)

        summary = self.summary_token.weight.expand(state.shape[0], 1, -1)
        state_token = self.state_projection(state).unsqueeze(1)
        tokens = torch.cat((summary, state_token, self.action_projection(actions)), dim=1)
        encoded = self.posterior_encoder(tokens + self.posterior_positions.weight,
                                         src_key_padding_mask=padding)
        mu, log_var = self.posterior_head(encoded[:, 0]).chunk(2, dim=-1)
        return mu, log_var

    def forward(self, image: torch.Tensor, lidar: torch.Tensor, state: torch.Tensor,
                actions: torch.Tensor | None = None, action_is_pad: torch.Tensor | None = None) -> ACTOutput:
        """Predict a chunk.

        Inputs:
            The input is a batch of tensors containing:
                image: Input images of shape (B, 3, H, W).
                lidar: LiDAR scans of shape (B, N).
                state: Robot states of shape (B, 2).
                actions: Action sequences of shape (B, K, 2) (training only).
                action_is_pad: Padding indicators of shape (B, K) (training only).
        
        Implementation guidelines:
            Support both inference and training, depending on whether actions are provided.
            During inference, use a zero latent vector and do not compute posterior distribution parameters.
            During training, obtain the latent distribution parameters from the action sequence and sample a latent vector during training. Use the mean as the latent vector in evaluation mode.
            Combine the input modalities to predict an action sequence.
            
        Returns:
            An ACTOutput containing:
            actions: Predicted action sequence of shape (B, K, action_dim).
            mu, log_var: Latent distribution parameters when available, otherwise None.

        Each sample's prediction must be independent of the other samples in the batch during evaluation.
        """
        batch_size = state.shape[0]
        mu = log_var = None
        if actions is None:
            latent = state.new_zeros((batch_size, self.cfg.latent_dim))
        else:
            mu, log_var = self.encode_posterior(state, actions, action_is_pad)
            latent = mu
            if self.training:
                latent = mu + (0.5 * log_var).exp() * torch.randn_like(mu)

        latent_type, state_type, lidar_type, image_type = self.modality_embeddings.weight.unbind()
        tokens = torch.cat((
            self.latent_projection(latent).unsqueeze(1) + latent_type,
            self.state_projection(state).unsqueeze(1) + state_type,
            self.lidar_encoder(lidar) + lidar_type,
            self.image_encoder(image) + image_type,
        ), dim=1)
        memory = self.memory_encoder(tokens)
        queries = self.action_queries.weight.expand(batch_size, -1, -1)
        predicted_actions = self.action_head(self.decoder(queries, memory))
        return ACTOutput(predicted_actions, mu, log_var)


def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """``KL( N(mu, diag(exp(log_var))) || N(0, I) )`` summed over the latent
    dimensions and averaged over the batch (closed form); a scalar tensor."""
    per_dimension = mu.square() + log_var.exp() - 1 - log_var
    return 0.5 * per_dimension.sum(dim=-1).mean()


def act_loss(out: ACTOutput, target: torch.Tensor, action_is_pad: torch.Tensor | None,
             kl_weight: float) -> dict[str, torch.Tensor]:
    """The ACT objective (all scalar tensors).

    * ``"l1"``: mean absolute error between ``out.actions`` and ``target``
      (``(B, K, 2)`` normalised actions) over all **non-padded** ``(b, k)``
      positions and both action dimensions (``action_is_pad`` ``(B, K)`` bool,
      ``None`` = nothing padded).  Padded positions must not influence the loss
      or its gradient;
    * ``"kl"``: :func:`kl_divergence` of ``out.mu``, ``out.log_var`` (zero if they
      are ``None``);
    * ``"loss"``: ``l1 + kl_weight * kl``.
    """
    predicted = out.actions
    if action_is_pad is not None:
        valid = ~action_is_pad
        predicted = predicted[valid]
        target = target[valid]
    absolute_error = (predicted - target).abs()
    # An entirely padded batch contributes zero reconstruction error and gradient.
    l1 = absolute_error.sum() / max(1, absolute_error.numel())
    kl = l1.new_zeros(())
    if out.mu is not None and out.log_var is not None:
        kl = kl_divergence(out.mu, out.log_var)
    return {"l1": l1, "kl": kl, "loss": l1 + kl_weight * kl}
