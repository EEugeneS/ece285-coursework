"""Assigned Ignite tutorial FID/IS for held-out histopathology generation."""
import argparse
import json
from pathlib import Path
import time

from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF
from torchvision.utils import save_image

from data import Histopathology, manifest_digest
from diffusion import Diffusion
from utils import environment, load_model, seed_everything, write_json


VARIANT = "ignite-0.5.3-tutorial-1000D-softmax"
PREPROCESSING = "RGB [0,1] -> PIL uint8 -> bilinear 299x299 -> tensor [0,1]"


def inception_input(images):
    return torch.stack([TF.to_tensor(TF.to_pil_image(image.cpu().clamp(0, 1)).resize(
        (299, 299), resample=Image.Resampling.BILINEAR)) for image in images])


class Evaluator:
    def __init__(self, root, device, batch_size=64):
        self.root, self.device, self.batch_size = Path(root), device, batch_size
        self.digest = manifest_digest(root)
        self.extractor = InceptionModel(return_features=False, device=device)
        self.real_features = {}

    @torch.no_grad()
    def features(self, images):
        features = self.extractor(inception_input(images).to(self.device)).cpu()
        if features.shape[1] != 1000 or not torch.allclose(features.sum(1), torch.ones(len(features)), atol=1e-4):
            raise RuntimeError("Unexpected Inception feature convention")
        return features

    def reference(self, split):
        if split in self.real_features:
            return self.real_features[split]
        cache = self.root / f"inception-{split}.npz"
        signature = dict(manifest_sha256=self.digest, variant=VARIANT,
                         preprocessing=PREPROCESSING, environment=environment(),
                         tf32=torch.backends.cudnn.allow_tf32,
                         deterministic=torch.backends.cudnn.deterministic)
        if cache.exists():
            with np.load(cache, allow_pickle=False) as packed:
                if json.loads(str(packed["signature"])) == signature:
                    self.real_features[split] = torch.from_numpy(packed["features"].copy())
                    return self.real_features[split]
        loader = DataLoader(Histopathology(self.root, split), batch_size=self.batch_size)
        features = torch.cat([self.features((batch+1)/2) for batch in loader])
        np.savez(cache, features=features.numpy(), signature=json.dumps(signature, sort_keys=True))
        self.real_features[split] = features
        return features

    @torch.no_grad()
    def compute(self, model, split, method="ddpm", steps=1000, seed=2027, output=None):
        real = self.reference(split)
        diffusion = Diffusion(self.device)
        initial = torch.randn(len(real), 3, 64, 64, generator=torch.Generator().manual_seed(seed))
        reverse_rng = torch.Generator(device=self.device).manual_seed(seed+1)
        fid = FID(num_features=1000, feature_extractor=nn.Identity(), device="cpu")
        score = InceptionScore(num_features=1000, feature_extractor=nn.Identity(), device="cpu")
        samples, sampling_seconds = [], 0.
        for start in range(0, len(real), self.batch_size):
            noise = initial[start:start+self.batch_size].to(self.device)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            began = time.monotonic()
            fake, trajectory = diffusion.sample(model, noise, method, steps, reverse_rng, trajectory=True)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            sampling_seconds += time.monotonic() - began
            images = (fake.cpu()+1)/2
            features = self.features(images)
            fid.update((features, real[start:start+len(images)]))
            score.update(features)
            samples.append(images)
            if output and start == 0:
                trajectory = [(noise[:1].cpu().clamp(-1,1)+1)/2] + [(x+1)/2 for x in trajectory]
                save_image(torch.cat(trajectory), Path(output).with_suffix(".trajectory.png"), nrow=7)
            print(json.dumps(dict(split=split, sampler=method, steps=steps,
                                  generated=start+len(images), total=len(real))), flush=True)
        fid_value, score_value = float(fid.compute()), float(score.compute())
        if not np.isfinite([fid_value, score_value]).all() or fid_value < -1e-5:
            raise FloatingPointError("Invalid generated image metrics")
        if output:
            images = torch.cat(samples)
            save_image(images[:64], Path(output).with_suffix(".png"), nrow=8)
            np.save(Path(output).with_suffix(".images.npy"),
                    (images.permute(0,2,3,1).numpy()*255).round().clip(0,255).astype(np.uint8))
        return dict(fid=max(0.,fid_value), inception_score=score_value, sampler=method,
                    sampling_steps=steps, ddim_eta=0 if method=="ddim" else None,
                    num_real=len(real), num_generated=len(real), split=split, seed=seed,
                    reverse_noise_seed=seed+1, sampling_seconds=sampling_seconds,
                    fid_variant=VARIANT, preprocessing=PREPROCESSING,
                    manifest_sha256=self.digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data/histopathology")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--method", choices=("ddpm","ddim"), default="ddpm")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2)
    seed_everything(args.seed)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model, state = load_model(args.checkpoint,args.device)
    evaluator = Evaluator(args.data_root,args.device,args.batch_size)
    if state["manifest_sha256"] != evaluator.digest:
        raise ValueError("Checkpoint and split differ")
    result = evaluator.compute(model,"test",args.method,args.steps,args.seed,output)
    result.update(training_step=state["step"], environment=environment(),
                  checkpoint=str(Path(args.checkpoint).resolve()))
    write_json(output,result)
    print(json.dumps(result),flush=True)
