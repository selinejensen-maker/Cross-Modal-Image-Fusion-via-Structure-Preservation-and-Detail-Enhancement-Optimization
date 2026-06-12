import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mamba_block import CNNLowFusionBlock, MambaFusionBlock, group_count
from models.unet_rf import RFUNet
from utils.wavelet_utils import DWT_IWT


class HighFrequencyEndpointNet(nn.Module):
    """
    Direction-wise high-frequency endpoint generator.

    LH/HL/HH are kept as independent channels. The initial modality weight comes
    from local directional energy, and a small CNN learns a bounded logit
    residual around that physical prior.
    """

    def __init__(self, channels=3, hidden_channels=32, eps=1e-6, gaussian_kernel=5, gaussian_sigma=1.0):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gaussian_kernel = gaussian_kernel
        self.register_buffer('gaussian_weight', self._make_gaussian_weight(channels, gaussian_kernel, gaussian_sigma))
        self.delta_net = nn.Sequential(
            nn.Conv2d(channels * 7, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, groups=hidden_channels, bias=False),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
        )

    @staticmethod
    def _make_gaussian_weight(channels, kernel_size, sigma):
        coords = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        yy, xx = torch.meshgrid(coords, coords, indexing='ij')
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)

    @staticmethod
    def _local_energy(hf):
        padded = F.pad(hf.pow(2), (1, 1, 1, 1), mode='reflect')
        return F.avg_pool2d(padded, kernel_size=3, stride=1)

    def _smooth(self, weight):
        pad = self.gaussian_kernel // 2
        padded = F.pad(weight, (pad, pad, pad, pad), mode='reflect')
        return F.conv2d(padded, self.gaussian_weight, groups=self.channels)

    def forward(self, hf_ir, hf_vis):
        energy_ir = self._local_energy(hf_ir)
        energy_vis = self._local_energy(hf_vis)
        alpha_prior = (energy_ir + self.eps) / (energy_ir + energy_vis + 2.0 * self.eps)
        alpha_prior = self._smooth(alpha_prior).clamp(0.02, 0.98)

        features = torch.cat(
            [
                hf_ir,
                hf_vis,
                (hf_ir - hf_vis).abs(),
                hf_ir.abs(),
                hf_vis.abs(),
                energy_ir,
                energy_vis,
            ],
            dim=1,
        )
        delta_logits = 2.0 * torch.tanh(self.delta_net(features))
        prior_logits = torch.logit(alpha_prior)
        alpha = torch.sigmoid(prior_logits + delta_logits).clamp(0.02, 0.98)
        hf_target = alpha * hf_ir + (1.0 - alpha) * hf_vis

        return hf_target, {
            'alpha': alpha,
            'alpha_prior': alpha_prior,
            'delta_logits': delta_logits,
            'energy_ir': energy_ir,
            'energy_vis': energy_vis,
        }


class FRMambaFuse(nn.Module):
    def __init__(self, gate_floor=0.15, low_mode='mamba', hf_endpoint='learned', use_rf=True):
        super().__init__()
        valid_low_modes = {'mamba', 'cnn'}
        valid_hf_endpoints = {'learned', 'max_rule'}
        if low_mode not in valid_low_modes:
            raise ValueError(f"low_mode must be one of {sorted(valid_low_modes)}, got {low_mode}")
        if hf_endpoint not in valid_hf_endpoints:
            raise ValueError(f"hf_endpoint must be one of {sorted(valid_hf_endpoints)}, got {hf_endpoint}")

        self.gate_floor = float(gate_floor)
        self.low_mode = low_mode
        self.hf_endpoint_mode = hf_endpoint
        self.use_rf = bool(use_rf)
        self.wavelet = DWT_IWT()
        if self.low_mode == 'mamba':
            self.low_fusion_block = MambaFusionBlock(in_channels=1, hidden_dim=64, out_channels=1)
        else:
            self.low_fusion_block = CNNLowFusionBlock(in_channels=1, hidden_dim=64, out_channels=1)
        if self.hf_endpoint_mode == 'learned':
            self.hf_endpoint = HighFrequencyEndpointNet(channels=3, hidden_channels=32)
        if self.use_rf:
            self.rf_unet = RFUNet(in_channels=9, out_channels=6, base_channels=64)

    def get_features(self, ir, vis):
        ll_ir, hf_ir = self.wavelet.forward_dwt(ir)
        ll_vis, hf_vis = self.wavelet.forward_dwt(vis)
        return ll_ir, hf_ir, ll_vis, hf_vis

    def fuse_low_frequency(self, ll_ir, ll_vis, return_alpha=False):
        return self.low_fusion_block(ll_ir, ll_vis, return_alpha=return_alpha)

    def get_high_frequency_target(self, hf_ir, hf_vis, return_info=False):
        if self.hf_endpoint_mode == 'learned':
            hf_target, info = self.hf_endpoint(hf_ir, hf_vis)
        else:
            energy_ir = HighFrequencyEndpointNet._local_energy(hf_ir)
            energy_vis = HighFrequencyEndpointNet._local_energy(hf_vis)
            alpha = (energy_ir >= energy_vis).to(hf_ir.dtype)
            delta_logits = torch.zeros_like(alpha)
            hf_target = alpha * hf_ir + (1.0 - alpha) * hf_vis
            info = {
                'alpha': alpha,
                'alpha_prior': alpha,
                'delta_logits': delta_logits,
                'energy_ir': energy_ir,
                'energy_vis': energy_vis,
            }
        return (hf_target, info) if return_info else hf_target

    @staticmethod
    def intensity_target(ir, vis, max_ratio=0.5):
        max_target = torch.max(ir, vis)
        mean_target = 0.5 * (ir + vis)
        return max_ratio * max_target + (1.0 - max_ratio) * mean_target

    def get_low_frequency_target(self, ir, vis, max_ratio=0.5):
        target_img = self.intensity_target(ir, vis, max_ratio=max_ratio)
        ll_target, _ = self.wavelet.forward_dwt(target_img)
        return ll_target

    def forward_train(self, ir, vis):
        ll_ir, hf_ir, ll_vis, hf_vis = self.get_features(ir, vis)
        ll_fused, low_alpha = self.fuse_low_frequency(ll_ir, ll_vis, return_alpha=True)
        hf_target, hf_info = self.get_high_frequency_target(hf_ir, hf_vis, return_info=True)
        return {
            'll_ir': ll_ir,
            'll_vis': ll_vis,
            'hf_ir': hf_ir,
            'hf_vis': hf_vis,
            'll_fused': ll_fused,
            'low_alpha': low_alpha,
            'hf_target': hf_target,
            'hf_alpha': hf_info['alpha'],
            'hf_alpha_prior': hf_info['alpha_prior'],
            'hf_delta_logits': hf_info['delta_logits'],
        }

    def apply_rf_gate(self, delta_hf, gate_logits):
        gate = self.gate_floor + (1.0 - self.gate_floor) * torch.sigmoid(gate_logits)
        return gate * delta_hf, gate

    def rollout_hf(self, hf_ir, hf_vis, steps=4, return_stats=False, return_gate_map=False):
        if not self.use_rf:
            raise RuntimeError("rollout_hf is unavailable when use_rf=False")

        z_t = hf_vis.clone()
        dt = 1.0 / max(int(steps), 1)
        gate_values = []
        gate_maps = []

        for i in range(max(int(steps), 1)):
            t = torch.full((hf_vis.shape[0],), i * dt, device=hf_vis.device, dtype=hf_vis.dtype)
            delta_hf, gate_logits = self.rf_unet(z_t, t, hf_ir, hf_vis)
            velocity, gate = self.apply_rf_gate(delta_hf, gate_logits)
            z_t = z_t + velocity * dt
            gate_values.append(gate.detach())
            if return_gate_map:
                gate_maps.append(gate.mean(dim=1, keepdim=True).detach())

        outputs = [z_t]
        if return_stats:
            gate_all = torch.cat([gate.flatten() for gate in gate_values])
            outputs.append(
                {
                    'gate_mean': gate_all.mean().item(),
                    'gate_std': gate_all.std(unbiased=False).item(),
                    'gate_min': gate_all.min().item(),
                    'gate_max': gate_all.max().item(),
                }
            )
        if return_gate_map:
            gate_map = torch.stack(gate_maps, dim=0).mean(dim=0) if gate_maps else torch.ones_like(hf_vis[:, :1])
            outputs.append(gate_map)
        return tuple(outputs) if len(outputs) > 1 else z_t

    @torch.no_grad()
    def inference(self, ir, vis, steps=6):
        ll_ir, hf_ir, ll_vis, hf_vis = self.get_features(ir, vis)
        ll_fused = self.fuse_low_frequency(ll_ir, ll_vis)
        if self.use_rf:
            hf_fused = self.rollout_hf(hf_ir, hf_vis, steps=steps)
        else:
            hf_fused = self.get_high_frequency_target(hf_ir, hf_vis)
        fused_img = self.wavelet.forward_iwt(ll_fused, hf_fused)
        return torch.clamp(fused_img, 0.0, 1.0)
