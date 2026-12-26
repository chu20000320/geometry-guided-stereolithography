"""One-channel LPBF networks, initialized without downloaded parameters."""

from pathlib import Path
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_local_timm_weight_map():
    return {}


def build_backbone(backbone_name, in_chans, out_dim, pretrained, img_size, **kwargs):
    model_names = {
        "caformer_s18": "caformer_s18.sail_in22k_ft_in1k",
        "swinv2_tiny": "swinv2_tiny_window16_256.ms_in1k",
    }
    return TimmBackbone(
        model_name=model_names[backbone_name],
        in_chans=in_chans,
        out_dim=out_dim,
        pretrained=False,
        img_size=img_size,
    )


def build_model(compiled, kind):
    if kind == "physics":
        model = PhysicsPredictorPDEPINN(
            "caformer_s18", 4, 5, pretrained=False, backbone_use_timm=True
        )
        model.field_head.requires_grad_(False)
    else:
        model = ImageRegressor(
            "swinv2_tiny",
            4,
            5,
            0,
            1,
            5,
            pretrained=False,
            use_physics=True,
            use_physics_feature=False,
        )
        model.reg_head.requires_grad_(False)
    return model


class TimmBackbone(nn.Module):
    """timm backbone 封装。"""

    def __init__(
        self,
        model_name,
        in_chans=1,
        out_dim=256,
        pretrained=False,
        img_size=224,
    ):
        super().__init__()

        try:
            import timm
        except Exception as e:
            raise ImportError("timm 未安装或不可用，请先安装 timm。") from e

        self.model_name = str(model_name)
        self.img_size = int(img_size)
        self.out_dim = int(out_dim)

        local_weight_map = _get_local_timm_weight_map()
        local_weight_path = local_weight_map.get(self.model_name, None)

        self.model = self._create_timm_model(
            timm=timm,
            model_name=self.model_name,
            in_chans=in_chans,
            pretrained=pretrained,
            img_size=self.img_size,
            local_weight_path=local_weight_path,
        )

        feat_dim = self._infer_feature_dim()

        self.proj = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def _create_timm_model(
        self,
        timm,
        model_name,
        in_chans,
        pretrained,
        img_size,
        local_weight_path=None,
    ):
        """
        创建 timm 模型。

        如果 pretrained=True 且本地权重存在，则优先使用本地权重，
        避免访问 HuggingFace。
        """
        pretrained_cfg_overlay = None

        if pretrained and local_weight_path is not None:
            local_weight_path = Path(local_weight_path)

            if local_weight_path.exists():
                print(f"[Backbone] Loading local pretrained weight: {local_weight_path}")
                pretrained_cfg_overlay = {
                    "file": str(local_weight_path),
                }
            else:
                print(f"[Backbone] Local weight not found: {local_weight_path}")

        kwargs_with_img_size = {
            "pretrained": bool(pretrained),
            "in_chans": int(in_chans),
            "num_classes": 0,
            "global_pool": "avg",
            "img_size": int(img_size),
        }

        kwargs_without_img_size = {
            "pretrained": bool(pretrained),
            "in_chans": int(in_chans),
            "num_classes": 0,
            "global_pool": "avg",
        }

        if pretrained_cfg_overlay is not None:
            kwargs_with_img_size["pretrained"] = True
            kwargs_with_img_size["pretrained_cfg_overlay"] = pretrained_cfg_overlay
            kwargs_without_img_size["pretrained"] = True
            kwargs_without_img_size["pretrained_cfg_overlay"] = pretrained_cfg_overlay

        try:
            return timm.create_model(
                model_name,
                **kwargs_with_img_size,
            )
        except TypeError:
            return timm.create_model(
                model_name,
                **kwargs_without_img_size,
            )

    def _infer_feature_dim(self):
        """推断 timm 模型输出特征维度。"""
        if hasattr(self.model, "num_features") and self.model.num_features is not None:
            return int(self.model.num_features)

        if hasattr(self.model, "feature_info"):
            try:
                return int(self.model.feature_info[-1]["num_chs"])
            except Exception:
                pass

        device = next(self.model.parameters()).device

        with torch.no_grad():
            dummy = torch.zeros(
                1,
                1,
                self.img_size,
                self.img_size,
                device=device,
            )
            feat = self.model(dummy)

            if isinstance(feat, (list, tuple)):
                feat = feat[-1]

            if feat.ndim == 4:
                feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
            elif feat.ndim == 3:
                feat = feat.mean(dim=1)
            elif feat.ndim == 2:
                pass
            else:
                feat = feat.flatten(1)

            return int(feat.shape[1])

    def forward(self, x):
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(
                x,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )

        feat = self.model(x)

        if isinstance(feat, (list, tuple)):
            feat = feat[-1]

        if feat.ndim == 4:
            feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        elif feat.ndim == 3:
            feat = feat.mean(dim=1)
        elif feat.ndim == 2:
            pass
        else:
            feat = feat.flatten(1)

        return self.proj(feat)


class FourierFeatures(nn.Module):
    """坐标 Fourier 编码，用于 PDE field head。仅为加载 ckpt 而保留。"""

    def __init__(self, in_dim=2, num_frequencies=8):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("freqs", freqs)
        self.out_dim = in_dim * num_frequencies * 2

    def forward(self, x):
        xb = x.unsqueeze(-1) * self.freqs
        xb = np.pi * xb
        return torch.cat([torch.sin(xb), torch.cos(xb)], dim=-1).flatten(start_dim=2)


class PhysicsPredictorPDEPINN(nn.Module):
    """与 phy 训练文件保持一致的单目标 physics predictor（这里仅用于推理）。"""

    def __init__(
        self,
        backbone_name: str,
        tabular_dim: int,
        physics_dim: int,
        feat_dim: int = 256,
        hidden_dim: int = 256,
        head_hidden_dim: int = 128,
        dropout: float = 0.10,
        pretrained: bool = False,
        backbone_use_timm: bool = False,
        coord_fourier_freqs: int = 8,
    ):
        super().__init__()

        self.tabular_dim = int(tabular_dim)
        self.physics_dim = int(physics_dim)
        self.hidden_dim = int(hidden_dim)

        self.backbone = build_backbone(
            backbone_name=backbone_name,
            in_chans=1,
            out_dim=feat_dim,
            pretrained=pretrained,
            img_size=256,
            use_timm_when_scratch=backbone_use_timm,
        )

        fused_dim = feat_dim + self.tabular_dim

        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.physics_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, head_hidden_dim),
                    nn.LayerNorm(head_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(head_hidden_dim, head_hidden_dim // 2),
                    nn.GELU(),
                    nn.Linear(head_hidden_dim // 2, 1),
                )
                for _ in range(self.physics_dim)
            ]
        )

        # field head / coord encoder 仅为兼容 PDE ckpt 而保留
        self.coord_encoder = FourierFeatures(in_dim=2, num_frequencies=coord_fourier_freqs)
        field_in_dim = hidden_dim + self.coord_encoder.out_dim
        self.field_head = nn.Sequential(
            nn.Linear(field_in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.register_buffer("log_vars", torch.zeros(self.physics_dim, dtype=torch.float32))

    def encode(self, image, tabular=None):
        image_feat = self.backbone(image)
        if tabular is not None and tabular.numel() > 0:
            feat = torch.cat([image_feat, tabular], dim=1)
        else:
            feat = image_feat
        return self.fusion(feat)

    def forward(self, image, tabular=None, return_feature=False):
        z = self.encode(image, tabular)
        physics = torch.cat([head(z) for head in self.physics_heads], dim=1)
        if return_feature:
            return {"physics": physics, "feature": z}
        return physics


class ImageRegressor(nn.Module):
    """独立可训练 backbone + 融合 physics 预测的回归器。"""

    def __init__(
        self,
        backbone_name: str,
        tabular_dim: int,
        physics_dim: int,
        physics_feat_dim: int,
        n_targets: int,
        ratio_bins: int,
        feat_dim: int = 256,
        hidden_dim: int = 256,
        head_hidden_dim: int = 128,
        dropout: float = 0.10,
        pretrained: bool = False,
        use_physics: bool = True,
        use_physics_feature: bool = False,
        use_heteroscedastic: bool = False,
        log_var_min: float = -7.0,
        log_var_max: float = 3.0,
    ):
        super().__init__()

        self.use_physics = bool(use_physics)
        self.use_physics_feature = bool(use_physics_feature)
        self.n_targets = int(n_targets)
        self.ratio_bins = int(ratio_bins)
        self.use_heteroscedastic = bool(use_heteroscedastic)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)

        self.backbone = build_backbone(
            backbone_name=backbone_name,
            in_chans=1,
            out_dim=feat_dim,
            pretrained=pretrained,
            img_size=256,
        )

        fused_dim = feat_dim + int(tabular_dim)
        if self.use_physics:
            fused_dim += int(physics_dim)
        if self.use_physics_feature:
            fused_dim += int(physics_feat_dim)

        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # n_resin / type1_ratio 回归头
        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, self.n_targets),
        )

        self.reg_log_var_head = None
        if self.use_heteroscedastic:
            self.reg_log_var_head = nn.Sequential(
                nn.Linear(hidden_dim, head_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden_dim, self.n_targets),
            )

        # type1_ratio 分箱分类辅助头
        self.ratio_bin_head = nn.Sequential(
            nn.Linear(hidden_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, self.ratio_bins),
        )

    def forward(self, image, tabular, physics_pred=None, physics_feat=None):
        img_feat = self.backbone(image)

        parts = [img_feat]
        if tabular is not None and tabular.numel() > 0:
            parts.append(tabular)
        if self.use_physics and physics_pred is not None:
            parts.append(physics_pred)
        if self.use_physics_feature and physics_feat is not None:
            parts.append(physics_feat)

        z = self.fusion(torch.cat(parts, dim=1))

        result = {
            "reg": self.reg_head(z),
            "ratio_bin_logits": self.ratio_bin_head(z),
        }
        if self.reg_log_var_head is not None:
            result["reg_log_var"] = self.reg_log_var_head(z).clamp(
                min=self.log_var_min,
                max=self.log_var_max,
            )
        return result
