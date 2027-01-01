import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CODEBOOK

# Encoder and Decoder from Traming Transformers:
# https://github.com/CompVis/taming-transformers/blob/master/taming/modules/diffusionmodules/model.py

def Normalize(channels):
    return nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6)


def swish(x):
    return x * torch.sigmoid(x)


class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm1 = Normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = Normalize(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x):
        h = self.conv1(swish(self.norm1(x)))
        h = self.conv2(swish(self.norm2(h)))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = Normalize(channels)
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Conv2d(channels, channels, kernel_size=1)
        self.v = nn.Conv2d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.norm(x)
        q = self.q(z).reshape(b, c, h * w).permute(0, 2, 1)     # (b, hw, c)
        k = self.k(z).reshape(b, c, h * w)                      # (b, c, hw)
        v = self.v(z).reshape(b, c, h * w)                      # (b, c, hw)

        attn = F.softmax(torch.bmm(q, k) * c ** -0.5, dim=2)    # (b, hw, hw)
        z = torch.bmm(v, attn.permute(0, 2, 1)).reshape(b, c, h, w)
        return x + self.proj_out(z)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode='nearest'))


class Level(nn.Module):
    # resnet blocks at one resolution, with attention only at 16x16
    def __init__(self, in_channels, out_channels, n_blocks, resolution):
        super().__init__()
        self.block = nn.ModuleList()
        self.attn = nn.ModuleList()
        for i in range(n_blocks):
            self.block.append(ResnetBlock(in_channels if i == 0 else out_channels, out_channels))
            if resolution == 16:
                self.attn.append(AttnBlock(out_channels))

    def forward(self, x):
        for i in range(len(self.block)):
            x = self.block[i](x)
            if len(self.attn) > 0:
                x = self.attn[i](x)
        return x


class Middle(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block_1 = ResnetBlock(channels, channels)
        self.attn_1 = AttnBlock(channels)
        self.block_2 = ResnetBlock(channels, channels)

    def forward(self, x):
        return self.block_2(self.attn_1(self.block_1(x)))


class Encoder(nn.Module):
    # (3, 256, 256) -> (z_channels, 16, 16)
    def __init__(self, channels=64, z_channels=256, img_size=256, mult=(1, 1, 2, 2, 4)):
        super().__init__()
        self.conv_in = nn.Conv2d(3, channels, kernel_size=3, padding=1)

        self.down = nn.ModuleList()
        in_channels, resolution = channels, img_size
        for i, m in enumerate(mult):
            level = Level(in_channels, channels * m, 2, resolution)
            in_channels = channels * m
            if i < len(mult) - 1:
                level.downsample = Downsample(in_channels)
                resolution //= 2
            self.down.append(level)

        self.mid = Middle(in_channels)
        self.norm_out = Normalize(in_channels)
        self.conv_out = nn.Conv2d(in_channels, z_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for i, level in enumerate(self.down):
            x = level(x)
            if i < len(self.down) - 1:
                x = level.downsample(x)
        x = self.mid(x)
        return self.conv_out(swish(self.norm_out(x)))


class Decoder(nn.Module):
    # (z_channels, 16, 16) -> (3, 256, 256)
    def __init__(self, channels=64, z_channels=256, img_size=256, mult=(1, 1, 2, 2, 4)):
        super().__init__()
        in_channels = channels * mult[-1]
        resolution = img_size // 2 ** (len(mult) - 1)
        self.conv_in = nn.Conv2d(z_channels, in_channels, kernel_size=3, padding=1)
        self.mid = Middle(in_channels)

        self.up = nn.ModuleList()
        for i in reversed(range(len(mult))):
            level = Level(in_channels, channels * mult[i], 3, resolution)
            in_channels = channels * mult[i]
            if i > 0:
                level.upsample = Upsample(in_channels)
                resolution *= 2
            self.up.insert(0, level)        # up[0] is the highest resolution

        self.norm_out = Normalize(in_channels)
        self.conv_out = nn.Conv2d(in_channels, 3, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.mid(self.conv_in(x))
        for i in reversed(range(len(self.up))):
            x = self.up[i](x)
            if i > 0:
                x = self.up[i].upsample(x)
        return self.conv_out(swish(self.norm_out(x)))


class VectorQuantizer(nn.Module):
    # from Taming Transformers
    def __init__(self, num_embeddings=1024, embedding_dim=256, beta=0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.beta = beta
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

        # how often each code is used (moving average)
        self.register_buffer('usage', torch.full((num_embeddings,), 1.0 / num_embeddings))

    def flatten(self, z):
        return z.float().permute(0, 2, 3, 1).reshape(-1, z.shape[1])        # (b * h * w, embedding_dim)

    def get_codes(self):
        return self.embedding.weight

    def nearest(self, z, codes):
        distances = (z ** 2).sum(1, keepdim=True) + (codes ** 2).sum(1) - 2 * z @ codes.t()
        return distances.argmin(1)

    def loss(self, z, z_q):
        # in the official code beta multiplies the codebook term, and not the commitment one as in the paper
        commitment_loss = F.mse_loss(z_q.detach(), z)
        codebook_loss = F.mse_loss(z_q, z.detach())
        return commitment_loss + self.beta * codebook_loss

    @torch.autocast('cuda', enabled=False)
    def forward(self, z):
        b, c, h, w = z.shape
        z = self.flatten(z)                 # (b*h*w, c)
        codes = self.get_codes()            # (1024, c)
        indices = self.nearest(z, codes)
        z_q = codes[indices]
        vq_loss = self.loss(z, z_q)

        # straight-through estimator: the gradient skips the quantization
        z_q = z + (z_q - z).detach()

        if self.training:
            self.update_usage(indices, z.detach())
        return z_q.view(b, h, w, c).permute(0, 3, 1, 2).contiguous(), vq_loss, indices.view(b, h * w)

    @torch.no_grad()
    def update_usage(self, indices, z):
        freq = torch.bincount(indices, minlength=self.num_embeddings).float() / len(indices)
        self.usage.mul_(0.99).add_(freq, alpha=0.01)

# new version of Vector Quantizer where we solved the codebook collapse issue by:
# 1. mapping codes and encoder outputs onto the unit sphere (https://arxiv.org/abs/2110.04627)
# 2. randomly restarting the embeddings (https://arxiv.org/pdf/2005.00341): every 200 steps the unused codes are replaced with outputs of the encoder
class NormalizedVectorQuantizer(VectorQuantizer):
    def __init__(self, num_embeddings=1024, embedding_dim=32, beta=0.25):
        super().__init__(num_embeddings, embedding_dim, beta)
        nn.init.normal_(self.embedding.weight)
        self.register_buffer('step', torch.zeros((), dtype=torch.long))
        self.register_buffer('n_restarted', torch.zeros((), dtype=torch.long))

    def flatten(self, z):
        return F.normalize(super().flatten(z), dim=1)

    def get_codes(self):
        return F.normalize(self.embedding.weight, dim=1)

    def nearest(self, z, codes):
        return (z @ codes.t()).argmax(1)

    def loss(self, z, z_q):
        commitment_loss = F.mse_loss(z_q.detach(), z)
        codebook_loss = F.mse_loss(z_q, z.detach())
        return codebook_loss + self.beta * commitment_loss

    @torch.no_grad()
    def update_usage(self, indices, z):
        super().update_usage(indices, z)
        self.step += 1
        if self.step % 200 == 0:
            # unused = less than 3% of the uniform frequency
            unused = (self.usage < 0.03 / self.num_embeddings).nonzero().flatten()
            if len(unused) > 0:
                random_idx = torch.randint(0, len(z), (len(unused),), device=z.device)
                self.embedding.weight.data[unused] = z[random_idx]
                self.usage[unused] = 1.0 / self.num_embeddings
                self.n_restarted += len(unused)


class VQModel(nn.Module):
    def __init__(self, cfg, z_channels=256):
        super().__init__()
        embedding_dim = cfg['embedding_dim']
        self.encoder = Encoder(cfg['channels'], z_channels, cfg['img_size'])
        self.decoder = Decoder(cfg['channels'], z_channels, cfg['img_size'])
        self.quant_conv = nn.Conv2d(z_channels, embedding_dim, kernel_size=1)

        Quantizer = VectorQuantizer if cfg['quantizer'] == 'taming' else NormalizedVectorQuantizer
        self.quantize = Quantizer(cfg['num_embeddings'], embedding_dim, cfg['beta'])
        self.post_quant_conv = nn.Conv2d(embedding_dim, z_channels, kernel_size=1)

    def forward(self, x):
        z = self.quant_conv(self.encoder(x))
        z_q, vq_loss, indices = self.quantize(z)
        x_recon = self.decoder(self.post_quant_conv(z_q))
        return x_recon, vq_loss, indices

    @torch.no_grad()
    def encode(self, x):
        # images -> indices of the codes, (b, 256)
        z = self.quant_conv(self.encoder(x))
        return self.quantize(z)[2]

    @torch.no_grad()
    def decode(self, indices):
        # indices of the codes -> images
        b, n = indices.shape
        size = int(n ** 0.5)
        z_q = self.quantize.get_codes()[indices].view(b, size, size, -1).permute(0, 3, 1, 2).contiguous()
        return self.decoder(self.post_quant_conv(z_q))


class Discriminator(nn.Module):
    # PatchGAN of pix2pix: each output looks at a 70x70 patch
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.discriminator = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=4, stride=2, padding=1),                                   # 256 -> 128
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(hidden_dim, hidden_dim * 2, kernel_size=4, stride=2, padding=1, bias=False),          # 128 -> 64
            nn.BatchNorm2d(hidden_dim * 2),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(hidden_dim * 2, hidden_dim * 4, kernel_size=4, stride=2, padding=1, bias=False),      # 64 -> 32
            nn.BatchNorm2d(hidden_dim * 4),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(hidden_dim * 4, hidden_dim * 8, kernel_size=4, stride=1, padding=1, bias=False),      # 32 -> 31
            nn.BatchNorm2d(hidden_dim * 8),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(hidden_dim * 8, 1, kernel_size=4, stride=1, padding=1),                               # 31 -> 30
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, 0.0, 0.02)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight, 1.0, 0.02)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.discriminator(x)


def load_codebook(name, runs, device):
    model = VQModel(CODEBOOK[name]).to(device)
    checkpoint = torch.load(os.path.join(runs, name, 'final.pt'), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    return model.eval()
