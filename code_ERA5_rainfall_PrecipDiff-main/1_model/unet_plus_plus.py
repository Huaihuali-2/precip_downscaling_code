"""UNet++ for Downscaling with Diffusion-ready Architecture
Supports downscaling tasks and reserves interfaces for subsequent integration of diffusion models"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class TimeEmbedding(nn.Module):
    """Time step embedding module (prepared for diffusion)"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Args:
            time: (B,) time step tensor
        Returns:
            (B, dim) time embedding"""
        device = time.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = time[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    """Create a normalization layer based on type string."""
    if norm_type == 'group':
        num_groups = min(32, num_channels)
        while num_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        return nn.GroupNorm(num_groups, num_channels)
    return nn.BatchNorm2d(num_channels)


class ConvBlock(nn.Module):
    """Basic convolution block"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: Optional[int] = None,
        use_time_emb: bool = False,
        norm_type: str = 'batch',
    ):
        super().__init__()
        self.use_time_emb = use_time_emb
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = _make_norm(norm_type, out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = _make_norm(norm_type, out_channels)
        
        if use_time_emb and time_emb_dim is not None:
            self.time_proj = nn.Linear(time_emb_dim, out_channels)
        
    def forward(self, x: torch.Tensor, time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.relu(self.norm1(self.conv1(x)))
        
        if self.use_time_emb and time_emb is not None:
            time_emb = self.time_proj(time_emb)
            time_emb = time_emb[:, :, None, None]
            x = x + time_emb
        
        x = F.relu(self.norm2(self.conv2(x)))
        return x


class UNetPlusPlus(nn.Module):
    """
    RainUNet++: lightweight UNet++ regression backbone (paper).

    Nested skip connections for multi-scale encoder–decoder fusion.
    Default depth=3 and base_channels=48 (reduced vs full CorrDiff).
    Optional time embedding for the diffusion / PrecipDiff stage.
    """
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 48,
        depth: int = 3,
        use_time_emb: bool = False,
        time_emb_dim: int = 128,
        norm_type: str = 'batch',
    ):
        """Args:
            in_channels: number of input channels
            out_channels: Number of output channels
            base_channels: number of base channels (default 48 in the paper)
            depth: network depth (paper default 3)
            use_time_emb: whether to use time embedding (for diffusion)
            time_emb_dim: time embedding dimension
            norm_type: normalization type ('batch' or 'group')"""
        super().__init__()
        self.depth = depth
        self.use_time_emb = use_time_emb
        self.out_channels = out_channels
        
        if use_time_emb:
            self.time_embed = TimeEmbedding(time_emb_dim)
        else:
            self.time_embed = None
        
        self.encoder = nn.ModuleList()
        for i in range(depth):
            in_ch = in_channels if i == 0 else base_channels * (2 ** (i - 1))
            out_ch = base_channels * (2 ** i)
            self.encoder.append(
                ConvBlock(in_ch, out_ch, time_emb_dim, use_time_emb, norm_type)
            )
        
        self.nodes = nn.ModuleList()
        for i in range(depth):
            level_nodes = nn.ModuleList()
            for j in range(depth - i):
                if i == 0:
                    in_ch = base_channels * (2 ** j)
                else:
                    left_ch = base_channels * (2 ** (j - 1)) if j > 0 else 0
                    down_ch = base_channels * (2 ** j)
                    right_down_ch = base_channels * (2 ** j) if j < depth - i else 0
                    in_ch = left_ch + down_ch + right_down_ch
                
                out_ch = base_channels * (2 ** j)
                level_nodes.append(
                    ConvBlock(in_ch, out_ch, time_emb_dim, use_time_emb, norm_type)
                )
            self.nodes.append(level_nodes)
        
        self.upsample_layers = {}
        for i in range(1, depth):
            for j in range(depth - i):
                key = (i, j)
                self.upsample_layers[key] = nn.Sequential(
                    nn.ConvTranspose2d(
                        base_channels * (2 ** (j + 1)),
                        base_channels * (2 ** j),
                        kernel_size=2,
                        stride=2
                    ),
                    _make_norm(norm_type, base_channels * (2 ** j))
                )
        self.upsample_layers = nn.ModuleDict({
            f"{i}_{j}": layer for (i, j), layer in self.upsample_layers.items()
        })
        
        # final output layer
        self.final_conv = nn.Conv2d(base_channels, out_channels, 1)
        
    def forward(
        self,
        x: torch.Tensor,
        time: Optional[torch.Tensor] = None,
        return_latent: bool = False,
    ) -> torch.Tensor:
        """Args:
            x: (B, C, H, W) input image
            time: (B,) optional time step (for diffusion)
            return_latent: whether to return intermediate layer features (used for latent space regularization)
        Returns:
            If return_latent=False: (B, out_channels, H, W) output image
            if return_latent=True: (output, latent_features)
                - output: (B, out_channels, H, W) output image
                - latent_features: (B, C_latent, H_latent, W_latent) middle layer features"""
        # time embedding
        time_emb = None
        if self.use_time_emb and time is not None:
            time_emb = self.time_embed(time)
        
        # Encoder path
        encoder_features = []
        for i, encoder_block in enumerate(self.encoder):
            x = encoder_block(x, time_emb)
            encoder_features.append(x)
            if i < self.depth - 1:
                x = F.max_pool2d(x, 2)
        
        # UNet++ dense connections
        # Construct the feature map: nodes[i][j] represents the j-th node of the i-th layer
        node_outputs = []
        
        for i in range(self.depth):
            level_outputs = []
            for j in range(self.depth - i):
                if i == 0:
                    # The lowest level: using encoder features
                    node_input = encoder_features[j]
                else:
                    # Upper layer: concatenate features from multiple sources
                    inputs = []
                    # From the left (previous node on the same level) - the spatial size of this node is the target size
                    target_h, target_w = None, None
                    if j > 0:
                        left_input = level_outputs[j - 1]
                        inputs.append(left_input)
                        target_h, target_w = left_input.shape[2], left_input.shape[3]
                    
                    # From below (lower corresponding node) - may need to be upsampled to target size
                    down_input = node_outputs[i - 1][j]
                    if target_h is not None and target_w is not None:
                        # If the target size has been determined and the sizes of the nodes below are different, upsampling is required.
                        if down_input.shape[2] != target_h or down_input.shape[3] != target_w:
                            down_input = F.interpolate(
                                down_input, 
                                size=(target_h, target_w), 
                                mode='bilinear', 
                                align_corners=False
                            )
                    else:
                        # If there is no target size yet, use the size of the node below as the target
                        target_h, target_w = down_input.shape[2], down_input.shape[3]
                    inputs.append(down_input)
                    
                    # From the lower right (the next node in the lower layer, upsampling is required)
                    # Condition: j < depth - i and j + 1 < len(node_outputs[i - 1])
                    if j < self.depth - i and j + 1 < len(node_outputs[i - 1]):
                        key = f"{i}_{j}"
                        if key in self.upsample_layers:
                            right_down_input = self.upsample_layers[key](
                                node_outputs[i - 1][j + 1]
                            )
                            # Make sure the space size of the lower right node is consistent with the target size
                            if right_down_input.shape[2] != target_h or right_down_input.shape[3] != target_w:
                                right_down_input = F.interpolate(
                                    right_down_input,
                                    size=(target_h, target_w),
                                    mode='bilinear',
                                    align_corners=False
                                )
                            inputs.append(right_down_input)
                    
                    node_input = torch.cat(inputs, dim=1) if len(inputs) > 0 else node_outputs[i - 1][j]
                
                # through node
                node_output = self.nodes[i][j](node_input, time_emb)
                level_outputs.append(node_output)
            
            node_outputs.append(level_outputs)
        
        # Use the topmost and leftmost node as the final feature
        final_feature = node_outputs[-1][0]
        
        # Extracting intermediate layer features for latent space regularization
        # Select features for the middle layer of the encoder (e.g. second layer)
        latent_features = None
        if return_latent and len(encoder_features) > 1:
            # Use features from the second layer of the encoder as latent features
            latent_features = encoder_features[min(1, len(encoder_features) - 1)]
        
        # final output
        output = self.final_conv(final_feature)
        
        if return_latent:
            return output, latent_features
        else:
            return output

