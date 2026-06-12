import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward, DWTInverse

class DWT_IWT(nn.Module):
    """
    基于 Haar 小波的离散小波变换与逆变换封装类。
    用于将图像解耦为低频 (LL) 和 高频 (LH, HL, HH 拼接)。
    """
    def __init__(self):
        super().__init__()
        # J=1 代表只做一级小波变换，wave='haar' 代表使用 Haar 小波，mode='reflect' 是边缘填充方式
        self.dwt = DWTForward(J=1, wave='haar', mode='reflect')
        self.iwt = DWTInverse(wave='haar', mode='reflect')

    def forward_dwt(self, x):
        """
        正向小波变换
        输入 x 形状: [Batch, Channel, Height, Width]
        """
        # yl 是低频 (LL), yh 是一个列表，yh[0] 包含了三个方向的高频 (LH, HL, HH)
        yl, yh = self.dwt(x)
        
        # yh[0] 的原始形状是 [Batch, Channel, 3, Height/2, Width/2]
        # 为了方便后续的 Rectified Flow 神经网络处理，我们把高频的 3 个方向在 Channel 维度拼接起来
        b, c, _, h, w = yh[0].shape
        high_freqs = yh[0].view(b, c * 3, h, w)
        
        # 返回 低频 LL [B, C, H/2, W/2] 和 拼接后的高频 HF [B, C*3, H/2, W/2]
        return yl, high_freqs

    def forward_iwt(self, yl, high_freqs):
        """
        逆向小波变换 (重建图像)
        输入 yl (低频) 和 high_freqs (被网络处理过的高频)
        """
        b, c_times_3, h, w = high_freqs.shape
        c = c_times_3 // 3
        
        # 把高频的通道拆回 pytorch_wavelets 需要的形状 [B, C, 3, H, W]
        yh = [high_freqs.view(b, c, 3, h, w)]
        
        # 逆变换，输出恢复到原始分辨率的图像 [Batch, Channel, Height*2, Width*2]
        x_recon = self.iwt((yl, yh))
        return x_recon

# ==========================================
# 本地防呆测试（检查张量维度是否正确，梯度是否丢失）
# ==========================================
if __name__ == '__main__':
    print("正在测试 小波变换模块 (Wavelet Utils)...")
    
    model = DWT_IWT()
    
    # 模拟一个 Batch 的红外图像特征 (B=2, C=1, H=128, W=128)
    # requires_grad=True 是为了验证反向传播时梯度会不会断开
    dummy_x = torch.randn(2, 1, 128, 128, requires_grad=True) 
    
    # 测试解耦
    ll, hf = model.forward_dwt(dummy_x)
    print(f"✅ 输入图像 Shape: {dummy_x.shape}")
    print(f"✅ 低频 LL Shape: {ll.shape} (分辨率应该减半)")
    print(f"✅ 高频 HF Shape: {hf.shape} (通道数应该变 3 倍)")
    
    # 测试重建
    recon_x = model.forward_iwt(ll, hf)
    print(f"✅ 重建图像 Shape: {recon_x.shape} (应与输入一致)")
    
    # 检查重建误差（由于是无损变换，误差应该接近于 0，通常在 1e-7 级别）
    diff = torch.abs(dummy_x - recon_x).max()
    print(f"✅ 重建最大误差: {diff.item():.8f}")
    
    # 检查梯度图是否连通
    loss = recon_x.sum()
    loss.backward()
    if dummy_x.grad is not None:
        print("✅ 梯度回传正常，小波变换支持深度学习自动求导！")
    else:
        print("❌ 警告：梯度回传失败！")