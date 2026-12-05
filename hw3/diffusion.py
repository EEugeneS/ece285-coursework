"""DDPM training equations and DDPM/DDIM reverse sampling."""
import torch


class Diffusion:
    def __init__(self, device, timesteps=1000):
        self.timesteps = timesteps
        self.beta = torch.linspace(1e-4, 0.02, timesteps, device=device)
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(0)
        previous = torch.cat([torch.ones(1, device=device), self.alpha_bar[:-1]])
        self.posterior_variance = self.beta * (1 - previous) / (1 - self.alpha_bar)
        self.posterior_x0 = self.beta * previous.sqrt() / (1 - self.alpha_bar)
        self.posterior_xt = (1 - previous) * self.alpha.sqrt() / (1 - self.alpha_bar)

    def add_noise(self, clean, t, noise):
        a = self.alpha_bar[t, None, None, None]
        return a.sqrt() * clean + (1 - a).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, noise, method="ddpm", steps=1000, generator=None, trajectory=False):
        if method not in ("ddpm", "ddim"):
            raise ValueError(method)
        if method == "ddpm" and steps != self.timesteps:
            raise ValueError("Ancestral DDPM uses all diffusion timesteps")
        if not 1 <= steps <= self.timesteps:
            raise ValueError("Invalid sampling step count")
        was_training = model.training
        model.eval()
        x, snapshots = noise.clone(), []
        sequence = torch.linspace(self.timesteps - 1, 0, steps).round().long().tolist()
        selected = set(torch.linspace(0, steps - 1, 6).round().long().tolist())
        try:
            for position, index in enumerate(sequence):
                t = torch.full((len(x),), index, device=x.device, dtype=torch.long)
                with torch.autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
                    predicted = model(x, t)
                predicted = predicted.float()
                a = self.alpha_bar[index]
                clean = ((x - (1-a).sqrt() * predicted) / a.sqrt()).clamp(-1, 1)
                if method == "ddpm":
                    x = self.posterior_x0[index] * clean + self.posterior_xt[index] * x
                    if index > 0:
                        z = torch.randn(x.shape, generator=generator, device=x.device)
                        x = x + self.posterior_variance[index].sqrt() * z
                else:
                    # eta=0 DDIM, with noise consistent with clipped x_0.
                    previous = sequence[position+1] if position+1 < len(sequence) else -1
                    a_previous = self.alpha_bar[previous] if previous >= 0 else x.new_tensor(1.)
                    consistent_noise = (x - a.sqrt() * clean) / (1-a).sqrt()
                    x = a_previous.sqrt() * clean + (1-a_previous).sqrt() * consistent_noise
                if trajectory and position in selected:
                    snapshots.append(x[:1].detach().cpu().clamp(-1, 1))
            return (x.clamp(-1, 1), snapshots) if trajectory else x.clamp(-1, 1)
        finally:
            model.train(was_training)
