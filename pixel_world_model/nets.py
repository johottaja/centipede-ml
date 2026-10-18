"""Deterministic visual embeddings and action-conditioned latent prediction."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

FRAME_STACK = 4
FRAME_GAP = 4
IMG_SIZE = 128


class VisualEncoder(nn.Module):
    def __init__(self, latent_dim=256, img_size=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(),
            nn.Conv2d(128, 128, 4, 2, 1), nn.GELU())
        self.project = nn.Linear(128 * (img_size // 16) ** 2, latent_dim)

    def forward(self, x):
        return self.project(self.encoder(x).flatten(1))


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width),
                                 nn.GELU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class ActionLatentDynamics(nn.Module):
    def __init__(self, latent_dim=256, hidden_width=256, blocks=3):
        super().__init__()
        self.input = nn.Linear(latent_dim + 10, hidden_width)
        self.blocks = nn.Sequential(*(ResidualBlock(hidden_width) for _ in range(blocks)))
        self.delta = nn.Linear(hidden_width, latent_dim)

    def forward(self, z, action):
        a = F.one_hot(action.long(), 10).to(z.dtype)
        return z + self.delta(self.blocks(self.input(torch.cat((z, a), -1))))


def embedding_regularization(z, std_target=1.0):
    """VICReg-style penalties across independent windows, not temporal copies."""
    std = (z.var(dim=0, unbiased=False) + 1e-4).sqrt()
    variance = F.relu(std_target - std).mean()
    centered = z - z.mean(dim=0)
    covariance = centered.T @ centered / max(len(z) - 1, 1)
    off_diagonal = covariance - torch.diag_embed(covariance.diagonal())
    decorrelation = off_diagonal.square().sum() / z.shape[-1]
    return variance, decorrelation, std


class JointWorldModel(nn.Module):
    def __init__(self, latent_dim=256, img_size=128, hidden_width=256, blocks=3):
        super().__init__()
        self.encoder = VisualEncoder(latent_dim, img_size)
        self.dynamics = ActionLatentDynamics(latent_dim, hidden_width, blocks)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.target_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_target(self, decay):
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True):
            target.lerp_(online, 1 - decay)

    @torch.no_grad()
    def future_targets(self, frames):
        flat = frames[:, 1:].flatten(0, 1)
        encoded = torch.cat([self.target_encoder(chunk) for chunk in flat.split(len(frames))])
        return encoded.reshape(len(frames), frames.shape[1] - 1, -1)

    def objective(self, frames, actions, mask, variance_weight=1.0,
                  covariance_weight=0.04, std_target=1.0):
        # frames: B x (H+1) x 4 x height x width; mask: B x H.
        initial = self.encoder(frames[:, 0])
        with torch.no_grad():
            targets = self.future_targets(frames)
        z = initial
        errors = []
        for step in range(actions.shape[1]):
            predicted = self.dynamics(z, actions[:, step])
            z = torch.where(mask[:, step, None].bool(), predicted, z)
            errors.append((z - targets[:, step]).square().mean(-1))
        errors = torch.stack(errors, dim=1)
        mse = (errors * mask).sum() / mask.sum().clamp_min(1)
        variance, covariance, std = embedding_regularization(initial, std_target)
        loss = mse + variance_weight * variance + covariance_weight * covariance
        return loss, {'latent_mse': mse.item(), 'variance': variance.item(),
                      'covariance': covariance.item(), 'latent_std': std.mean().item(),
                      'below_target_fraction': (std < std_target).float().mean().item()}

    @torch.no_grad()
    def rollout_metrics(self, frames, actions, mask):
        z = self.encoder(frames[:, 0])
        persistence = z
        shuffled = z
        targets = self.future_targets(frames)
        # Deterministic batch permutation; batch size one uses a different action.
        wrong_actions = actions.roll(1, 0) if len(actions) > 1 else (actions + 1) % 10
        result = {}
        sums = {'latent_mse': 0., 'persistence_mse': 0., 'shuffled_action_mse': 0.}
        count = 0.
        for step in range(actions.shape[1]):
            valid = mask[:, step]
            z = torch.where(valid[:, None].bool(), self.dynamics(z, actions[:, step]), z)
            shuffled = torch.where(valid[:, None].bool(), self.dynamics(shuffled, wrong_actions[:, step]), shuffled)
            count += valid.sum().item()
            for name, prediction in [('latent_mse', z), ('persistence_mse', persistence),
                                     ('shuffled_action_mse', shuffled)]:
                sums[name] += (((prediction - targets[:, step]).square().mean(-1)) * valid).sum().item()
            if step + 1 in (1, 5, 15):
                for name, value in sums.items():
                    result[f'{name}_{step+1}'] = (value, count)
        return result
