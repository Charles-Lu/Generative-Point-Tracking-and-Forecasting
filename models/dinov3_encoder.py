import torch
import torch.nn as nn

from models.utils import init_all_weights


class DINOv3Encoder(nn.Module):
    """Pretrained DINOv3 ViT-S/16 returning normalized patch features of four layers.

    Each selected layer output is normalized by its own LayerNorm (feature_norms)
    and the results are concatenated along channels in layer order.
    Output: (B, H/16 * W/16, total_dim) with total_dim = 4 * 384 = 1536. The
    features are not upsampled here; GenPointsModel upsamples them.
    """

    def __init__(
            self,
            code_dir,
            weights_path,
            image_size,
    ):
        super().__init__()

        self.vision_backbone = torch.hub.load(
            code_dir,
            "dinov3_vits16",
            source='local',
            weights=weights_path,
        )

        # One-based indices of the transformer blocks whose outputs are used.
        self.encoder_layer_indices = (3, 6, 9, 12)
        self.num_feature_layers = len(self.encoder_layer_indices)

        self.patch_size = 16
        self.dim = self.vision_backbone.blocks[0].attn.qkv.in_features  # 384 for ViT-S/16
        self.total_dim = self.dim * self.num_feature_layers  # 384 * 4 = 1536

        assert image_size[0] % self.patch_size == 0 and image_size[1] % self.patch_size == 0, "Image size must be divisible by patch size"

        self.vision_backbone.eval()
        self.vision_backbone.requires_grad_(False)

        self.feature_norms = nn.ModuleList([nn.LayerNorm(self.dim) for _ in range(self.num_feature_layers)])

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision_backbone.eval()
        return self

    def init_weights(self):
        # The pretrained backbone keeps its weights; only the feature norms are initialized.
        init_all_weights(self.feature_norms)

    def forward(self, img):
        with torch.no_grad():
            # Outputs of all twelve blocks of the 12-block ViT-S/16.
            all_layers = self.vision_backbone.get_intermediate_layers(img, n=12)

        layers = [all_layers[i - 1] for i in self.encoder_layer_indices]
        features = [norm(layer) for norm, layer in zip(self.feature_norms, layers)]  # each (B, N, C)
        return torch.cat(features, dim=-1)  # (B, N, C * num_layers)
