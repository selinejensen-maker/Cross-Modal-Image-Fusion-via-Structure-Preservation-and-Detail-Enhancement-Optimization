import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia


class VelocityMatchingLoss(nn.Module):
    def forward(self, v_pred, z_0, z_1):
        return F.mse_loss(v_pred, z_1 - z_0)


class HFFidelityLoss(nn.Module):
    def forward(self, pred_hf, hf_target):
        return F.l1_loss(pred_hf, hf_target)


class IntensityLoss(nn.Module):
    def __init__(self, max_ratio=0.5):
        super().__init__()
        self.max_ratio = max_ratio

    def forward(self, fused_img, ir_img, vis_img):
        max_target = torch.max(ir_img, vis_img)
        mean_target = 0.5 * (ir_img + vis_img)
        target = self.max_ratio * max_target + (1.0 - self.max_ratio) * mean_target
        return F.l1_loss(fused_img, target)


class GradientLoss(nn.Module):
    def forward(self, fused_img, ir_img, vis_img):
        grad_fused = kornia.filters.spatial_gradient(fused_img).abs().sum(dim=2)
        grad_ir = kornia.filters.spatial_gradient(ir_img).abs().sum(dim=2)
        grad_vis = kornia.filters.spatial_gradient(vis_img).abs().sum(dim=2)
        target_grad = torch.max(grad_ir, grad_vis)
        return F.l1_loss(grad_fused, target_grad)


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size

    def forward(self, fused_img, ir_img, vis_img):
        loss_ir = kornia.losses.ssim_loss(fused_img, ir_img, window_size=self.window_size)
        loss_vis = kornia.losses.ssim_loss(fused_img, vis_img, window_size=self.window_size)
        return 0.5 * (loss_ir + loss_vis)


class CorrelationLoss(nn.Module):
    def forward(self, fused_img, ir_img, vis_img):
        return 0.5 * (self._cc_loss(fused_img, ir_img) + self._cc_loss(fused_img, vis_img))

    @staticmethod
    def _cc_loss(pred, target):
        pred_m = pred - pred.mean(dim=(2, 3), keepdim=True)
        target_m = target - target.mean(dim=(2, 3), keepdim=True)
        cov = (pred_m * target_m).sum(dim=(2, 3), keepdim=True)
        pred_var = pred_m.pow(2).sum(dim=(2, 3), keepdim=True)
        target_var = target_m.pow(2).sum(dim=(2, 3), keepdim=True)
        cc = cov / (torch.sqrt(pred_var * target_var) + 1e-8)
        return 1.0 - cc.mean()


class SaturationLoss(nn.Module):
    def __init__(self, lower=0.0, upper=1.0):
        super().__init__()
        self.lower = lower
        self.upper = upper

    def forward(self, fused_img):
        return F.relu(fused_img - self.upper).mean() + F.relu(self.lower - fused_img).mean()


class ImageReconstructionLoss(nn.Module):
    def __init__(
        self,
        lambda_int=0.6,
        lambda_grad=2.0,
        lambda_ssim=3.0,
        lambda_corr=0.0,
        lambda_sat=0.0,
        intensity_max_ratio=0.5,
        window_size=11,
    ):
        super().__init__()
        self.int_loss = IntensityLoss(max_ratio=intensity_max_ratio)
        self.grad_loss = GradientLoss()
        self.ssim_loss = SSIMLoss(window_size=window_size)
        self.corr_loss = CorrelationLoss()
        self.sat_loss = SaturationLoss()
        self.lambda_int = lambda_int
        self.lambda_grad = lambda_grad
        self.lambda_ssim = lambda_ssim
        self.lambda_corr = lambda_corr
        self.lambda_sat = lambda_sat

    def forward(self, fused_img, ir_img, vis_img):
        components = {
            'int': self.int_loss(fused_img, ir_img, vis_img),
            'grad': self.grad_loss(fused_img, ir_img, vis_img),
            'ssim': self.ssim_loss(fused_img, ir_img, vis_img),
            'corr': self.corr_loss(fused_img, ir_img, vis_img),
            'sat': self.sat_loss(fused_img),
        }
        weighted = {
            'int': self.lambda_int * components['int'],
            'grad': self.lambda_grad * components['grad'],
            'ssim': self.lambda_ssim * components['ssim'],
            'corr': self.lambda_corr * components['corr'],
            'sat': self.lambda_sat * components['sat'],
        }
        return sum(weighted.values()), components, weighted


class EndpointImageLoss(nn.Module):
    def __init__(self, lambda_grad=1.0, lambda_ssim=1.0):
        super().__init__()
        self.grad_loss = GradientLoss()
        self.ssim_loss = SSIMLoss()
        self.lambda_grad = lambda_grad
        self.lambda_ssim = lambda_ssim

    def forward(self, endpoint_img, ir_img, vis_img):
        components = {
            'grad': self.grad_loss(endpoint_img, ir_img, vis_img),
            'ssim': self.ssim_loss(endpoint_img, ir_img, vis_img),
        }
        weighted = {
            'grad': self.lambda_grad * components['grad'],
            'ssim': self.lambda_ssim * components['ssim'],
        }
        return sum(weighted.values()), components, weighted


class AlphaTotalVariationLoss(nn.Module):
    def forward(self, alpha):
        tv_h = (alpha[:, :, 1:, :] - alpha[:, :, :-1, :]).abs().mean()
        tv_w = (alpha[:, :, :, 1:] - alpha[:, :, :, :-1]).abs().mean()
        return tv_h + tv_w


class DeltaRegularizationLoss(nn.Module):
    def forward(self, delta_logits):
        return delta_logits.abs().mean()


class TotalLoss(nn.Module):
    def __init__(self, lambda_flow=1.5, lambda_hf=5.0):
        super().__init__()
        self.flow_loss = VelocityMatchingLoss()
        self.hf_loss = HFFidelityLoss()
        self.lambda_flow = lambda_flow
        self.lambda_hf = lambda_hf

    def forward(self, pred_velocity, z_0, z_1, pred_hf, hf_target):
        flow = self.flow_loss(pred_velocity, z_0, z_1)
        hf = self.hf_loss(pred_hf, hf_target)
        components = {'flow': flow, 'hf': hf}
        weighted = {
            'flow': self.lambda_flow * flow,
            'hf': self.lambda_hf * hf,
        }
        return sum(weighted.values()), components, weighted


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_loss = ImageReconstructionLoss().to(device)
    total_loss = TotalLoss().to(device)
    endpoint_loss = EndpointImageLoss().to(device)

    fused = torch.rand(2, 1, 128, 128, device=device, requires_grad=True)
    ir = torch.rand(2, 1, 128, 128, device=device)
    vis = torch.rand(2, 1, 128, 128, device=device)
    pred_v = torch.randn(2, 3, 64, 64, device=device, requires_grad=True)
    z0 = torch.randn(2, 3, 64, 64, device=device)
    z1 = torch.randn(2, 3, 64, 64, device=device)
    pred_hf = torch.randn(2, 3, 64, 64, device=device, requires_grad=True)

    loss_img, _, _ = image_loss(fused, ir, vis)
    loss_rf, _, _ = total_loss(pred_v, z0, z1, pred_hf, z1)
    loss_endpoint, _, _ = endpoint_loss(fused, ir, vis)
    (loss_img + loss_rf + loss_endpoint).backward()
    print("loss backward ok")
