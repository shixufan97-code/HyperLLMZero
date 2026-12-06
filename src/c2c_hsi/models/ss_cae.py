"""Canonical SS-CAE model; extracted without changing model definitions."""

import torch
import torch.nn as nn

class SpectralEncoder(nn.Module):
    """Extract per-pixel spectral signatures, then relate them across the patch."""

    def __init__(self, bands=270, hidden=128, heads=4):
        super().__init__()
        self.bands = bands
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(64, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):
        b, _c, h, w = x.shape
        x = x[:, :self.bands]
        x = x.permute(0, 2, 3, 1).contiguous().view(b * h * w, 1, self.bands)
        f = self.conv(x).mean(dim=-1)
        f = f.view(b, h * w, -1)
        attn, _ = self.attn(f, f, f)
        f = self.norm(f + attn)
        return f.view(b, h, w, -1).permute(0, 3, 1, 2).contiguous()


class PosEncoding(nn.Module):
    """Relative patch coordinates; absolute scene coordinates stay out of this branch."""

    def forward(self, x):
        b, _c, h, w = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        pos = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        return torch.cat([x, pos], dim=1)


class SpatialEncoder(nn.Module):
    """Learn local spatial structure from the mean spectral intensity plus position."""

    def __init__(self, hidden=128, spectral_bands=270):
        super().__init__()
        self.spectral_bands = spectral_bands
        self.pos = PosEncoding()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x):
        x = x[:, :self.spectral_bands].mean(dim=1, keepdim=True)
        x = self.pos(x)
        return self.net(x)


class Fusion(nn.Module):
    """Cross-attention: spectral queries retrieve spatial context."""

    def __init__(self, hidden=128, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.out_norm = nn.LayerNorm(hidden)

    def forward(self, spec, spa):
        b, c, h, w = spec.shape
        spec_seq = spec.flatten(2).transpose(1, 2)
        spa_seq = spa.flatten(2).transpose(1, 2)
        fused, _ = self.attn(spec_seq, spa_seq, spa_seq)
        fused = self.norm(spec_seq + fused)
        fused = self.out_norm(fused + self.ffn(fused))
        return fused.transpose(1, 2).view(b, c, h, w).contiguous()


class Decoder(nn.Module):
    def __init__(self, hidden=128, bands=272):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 96, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, bands, kernel_size=3, padding=1),
        )

    def forward(self, z):
        return self.net(z)


class SSCAE(nn.Module):
    def __init__(self, bands=272, spectral_bands=270, hidden=128):
        super().__init__()
        self.bands = bands
        self.spectral_bands = spectral_bands
        self.hidden = hidden
        self.spectral_encoder = SpectralEncoder(spectral_bands, hidden)
        self.spatial_encoder = SpatialEncoder(hidden, spectral_bands)
        self.fusion = Fusion(hidden)
        self.latent_refine = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
        )
        self.decoder = Decoder(hidden, bands)
        self.proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 128),
        )

    def encode(self, x):
        spec = self.spectral_encoder(x)
        spa = self.spatial_encoder(x)
        h = self.fusion(spec, spa)
        z_map = self.latent_refine(h)
        logvar = torch.zeros_like(z_map)
        return z_map, logvar

    def reparameterize(self, mu, logvar):
        return mu

    def decode(self, z):
        return self.decoder(z)

    def project(self, z):
        return self.proj(global_pool(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu
        return self.decode(z), z, mu, logvar


class LongKou3DCVAE(nn.Module):
    """Compatibility wrapper for the old file/class name used downstream.

    The real latent is a [B, 128, 9, 9] map. For legacy diffusion scripts that
    expect [B, 128], forward() returns globally pooled mu as the second value.
    """

    def __init__(self, in_channels=1, num_bands=272, latent_dim=128, spectral_bands=270, patch_size=9):
        super().__init__()
        self.in_channels = in_channels
        self.num_bands = num_bands
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.core = SSCAE(bands=num_bands, spectral_bands=spectral_bands, hidden=latent_dim)
        self.to_pure_semantic = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
        )

    @staticmethod
    def _to_2d_patch(x):
        was_5d = x.ndim == 5
        if was_5d:
            x = x[:, 0]
        if x.ndim != 4:
            raise ValueError(f"Expected [B,1,C,H,W] or [B,C,H,W], got {tuple(x.shape)}")
        return x, was_5d

    def encode_map(self, x):
        x, _ = self._to_2d_patch(x)
        return self.core.encode(x)

    def encode(self, x):
        mu_map, logvar_map = self.encode_map(x)
        return global_pool(mu_map), global_pool(logvar_map)

    def reparameterize(self, mu, logvar):
        if mu.ndim == 4:
            return self.core.reparameterize(mu, logvar)
        return mu

    def decode(self, z):
        vector_input = z.ndim in (2, 3)
        if z.ndim == 3 and z.size(1) == 1:
            z = z[:, 0]
        if z.ndim == 2:
            z = z[:, :, None, None].expand(-1, -1, self.patch_size, self.patch_size).contiguous()
        if z.ndim != 4:
            raise ValueError(f"Expected latent [B,128], [B,1,128], or [B,128,H,W], got {tuple(z.shape)}")
        x_rec = self.core.decode(z)
        return x_rec.unsqueeze(1) if vector_input else x_rec

    def forward_maps(self, x):
        x2d, was_5d = self._to_2d_patch(x)
        x_rec, z, mu, logvar = self.core(x2d)
        if was_5d:
            x_rec = x_rec.unsqueeze(1)
        return x_rec, z, mu, logvar

    def forward(self, x):
        x_rec, _z_map, mu_map, logvar_map = self.forward_maps(x)
        mu = global_pool(mu_map)
        logvar = global_pool(logvar_map)
        pure_semantic_feat = self.to_pure_semantic(mu)
        return x_rec, mu, logvar, pure_semantic_feat


def global_pool(z):
    return z.mean(dim=(2, 3))
