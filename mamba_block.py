import torch
import torch.nn as nn
from mamba_ssm import Mamba


def group_count(channels, preferred=8):
    return preferred if channels % preferred == 0 else 1


class ConvGNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = torch.amax(x, dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))


class MultiDilationDepthwiseBlock(nn.Module):
    def __init__(self, channels, dilations=(1, 2, 3)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        groups=channels,
                        bias=False,
                    ),
                    nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                    nn.GroupNorm(group_count(channels), channels),
                    nn.GELU(),
                )
                for dilation in dilations
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * len(dilations), channels, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(channels), channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))


class FourDirectionMamba(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mamba = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2)
        self.norm = nn.GroupNorm(group_count(channels), channels)

    def _scan(self, x, direction):
        b, c, h, w = x.shape
        if direction == 'lr':
            seq = x.flatten(2).transpose(1, 2)
            out = self.mamba(seq).transpose(1, 2).view(b, c, h, w)
        elif direction == 'rl':
            flipped = torch.flip(x, dims=[3])
            seq = flipped.flatten(2).transpose(1, 2)
            out = self.mamba(seq).transpose(1, 2).view(b, c, h, w)
            out = torch.flip(out, dims=[3])
        elif direction == 'tb':
            transposed = x.transpose(2, 3).contiguous()
            seq = transposed.flatten(2).transpose(1, 2)
            out = self.mamba(seq).transpose(1, 2).view(b, c, w, h).transpose(2, 3).contiguous()
        elif direction == 'bt':
            flipped = torch.flip(x, dims=[2]).transpose(2, 3).contiguous()
            seq = flipped.flatten(2).transpose(1, 2)
            out = self.mamba(seq).transpose(1, 2).view(b, c, w, h).transpose(2, 3).contiguous()
            out = torch.flip(out, dims=[2])
        else:
            raise ValueError(f"Unknown scan direction: {direction}")
        return out

    def forward(self, x):
        out = (
            self._scan(x, 'lr')
            + self._scan(x, 'rl')
            + self._scan(x, 'tb')
            + self._scan(x, 'bt')
        ) * 0.25
        return self.norm(out + x)


class MambaFusionBlock(nn.Module):
    """
    Low-frequency fusion block for LL bands.

    The module learns an implicit spatial modality weight, then combines global
    four-direction Mamba modeling with local multi-dilation convolution.
    """

    def __init__(self, in_channels=1, hidden_dim=64, out_channels=1):
        super().__init__()
        del in_channels
        self.ir_stem = ConvGNAct(1, hidden_dim, kernel_size=3)
        self.vis_stem = ConvGNAct(1, hidden_dim, kernel_size=3)
        self.base_proj = ConvGNAct(hidden_dim * 2, hidden_dim, kernel_size=1)
        self.low_attention = SpatialAttention(kernel_size=7)
        self.global_branch = FourDirectionMamba(hidden_dim)
        self.local_branch = MultiDilationDepthwiseBlock(hidden_dim, dilations=(1, 2, 3))
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(hidden_dim), hidden_dim),
            nn.GELU(),
        )
        self.out_head = nn.Conv2d(hidden_dim, out_channels, kernel_size=1)

    def forward(self, ll_ir, ll_vis, return_alpha=False):
        feat_ir = self.ir_stem(ll_ir)
        feat_vis = self.vis_stem(ll_vis)
        x_base = self.base_proj(torch.cat([feat_ir, feat_vis], dim=1))
        low_alpha = self.low_attention(x_base)
        x_guided = feat_ir * low_alpha + feat_vis * (1.0 - low_alpha)

        global_feat = self.global_branch(x_guided)
        local_feat = self.local_branch(x_guided)
        fused_feat = self.fusion(torch.cat([global_feat, local_feat], dim=1)) + x_base

        ll_base = low_alpha * ll_ir + (1.0 - low_alpha) * ll_vis
        residual = 0.1 * torch.tanh(self.out_head(fused_feat))
        ll_fused = ll_base + residual

        if return_alpha:
            return ll_fused, low_alpha
        return ll_fused


class CNNLowFusionBlock(nn.Module):
    """Fair CNN/MDC low-frequency baseline used for the low-frequency ablation."""

    def __init__(self, in_channels=1, hidden_dim=64, out_channels=1):
        super().__init__()
        del in_channels
        self.ir_stem = ConvGNAct(1, hidden_dim, kernel_size=3)
        self.vis_stem = ConvGNAct(1, hidden_dim, kernel_size=3)
        self.base_proj = ConvGNAct(hidden_dim * 2, hidden_dim, kernel_size=1)
        self.low_attention = SpatialAttention(kernel_size=7)
        self.local_stack = nn.Sequential(
            MultiDilationDepthwiseBlock(hidden_dim, dilations=(1, 2, 3)),
            MultiDilationDepthwiseBlock(hidden_dim, dilations=(1, 2, 3)),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(hidden_dim), hidden_dim),
            nn.GELU(),
        )
        self.out_head = nn.Conv2d(hidden_dim, out_channels, kernel_size=1)

    def forward(self, ll_ir, ll_vis, return_alpha=False):
        feat_ir = self.ir_stem(ll_ir)
        feat_vis = self.vis_stem(ll_vis)
        x_base = self.base_proj(torch.cat([feat_ir, feat_vis], dim=1))
        low_alpha = self.low_attention(x_base)
        x_guided = feat_ir * low_alpha + feat_vis * (1.0 - low_alpha)

        local_feat = self.local_stack(x_guided)
        fused_feat = self.fusion(torch.cat([local_feat, x_base], dim=1)) + x_base
        ll_base = low_alpha * ll_ir + (1.0 - low_alpha) * ll_vis
        residual = 0.1 * torch.tanh(self.out_head(fused_feat))
        ll_fused = ll_base + residual

        if return_alpha:
            return ll_fused, low_alpha
        return ll_fused


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MambaFusionBlock(hidden_dim=64).to(device)
    ll_ir = torch.randn(2, 1, 64, 64, device=device, requires_grad=True)
    ll_vis = torch.randn(2, 1, 64, 64, device=device)
    ll_fused, alpha = model(ll_ir, ll_vis, return_alpha=True)
    print(f"ll_fused={tuple(ll_fused.shape)}, alpha={tuple(alpha.shape)}")
    ll_fused.mean().backward()
    print("backward ok")
