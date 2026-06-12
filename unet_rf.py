import torch
import torch.nn as nn

class DWConvBlock(nn.Module):
    """深度可分离卷积块：极大减少参数，提升感受野"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dw_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.pw_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.norm = nn.GroupNorm(8, out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.dw_conv(x)
        x = self.pw_conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x

class RFUNet(nn.Module):
    """
    4层感受野增强版 DW-UNet
    输入: z_t (3), hf_ir (3), hf_vis (3) -> 共 9 通道
    """
    def __init__(self, in_channels=9, out_channels=6, base_channels=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, base_channels),
            nn.GELU(),
            nn.Linear(base_channels, base_channels)
        )
        
        self.inc = DWConvBlock(in_channels, base_channels)
        
        # 4层下采样 (感受野全面打开)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DWConvBlock(base_channels, base_channels*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DWConvBlock(base_channels*2, base_channels*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DWConvBlock(base_channels*4, base_channels*8))
        
        # 4层上采样
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = DWConvBlock(base_channels*12, base_channels*4)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = DWConvBlock(base_channels*6, base_channels*2)
        
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = DWConvBlock(base_channels*3, base_channels)
        
        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, z_t, t, hf_ir, hf_vis):
        # 拼接条件 (不需要原来的 hf_base 了)
        x = torch.cat([z_t, hf_ir, hf_vis], dim=1)
        
        t_emb = self.time_mlp(t.unsqueeze(1))
        t_emb = t_emb.unsqueeze(-1).unsqueeze(-1)
        
        # Encoder
        x0 = self.inc(x) + t_emb
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        
        # Decoder 伴随 Skip Connection
        u2 = self.up3(x3)
        u2 = self.dec3(torch.cat([u2, x2], dim=1))
        
        u1 = self.up2(u2)
        u1 = self.dec2(torch.cat([u1, x1], dim=1))
        
        u0 = self.up1(u1)
        u0 = self.dec1(torch.cat([u0, x0], dim=1))
        
        out = self.outc(u0)
        delta_hf, gate_logits = torch.chunk(out, 2, dim=1)
        return delta_hf, gate_logits
