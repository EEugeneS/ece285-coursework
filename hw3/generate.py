"""Generate a fixed DDPM batch and a trajectory emphasizing late denoising."""
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from diffusion import Diffusion
from utils import environment, load_model, seed_everything, write_json


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--out",default="runs/ddpm_seed285/generated")
    p.add_argument("--seed",type=int,default=2027)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    torch.set_num_threads(2)
    seed_everything(args.seed)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    model,state=load_model(args.checkpoint,args.device)
    # Match the first batch of the 1,000-image test evaluation exactly.
    noise=torch.randn(1000,3,64,64,generator=torch.Generator().manual_seed(args.seed))[:64].to(args.device)
    reverse_rng=torch.Generator(device=args.device).manual_seed(args.seed+1)
    times=[1000,500,200,100,50,10]
    snapshots=[]
    def record_input(module,inputs):
        images,t=inputs
        if int(t[0])+1 in times:
            snapshots.append(images[:1].detach().cpu().clamp(-1,1))
    hook=model.register_forward_pre_hook(record_input)
    try:
        images=Diffusion(args.device).sample(model,noise,"ddpm",1000,reverse_rng)
    finally:
        hook.remove()
    assert len(snapshots)==len(times)
    snapshots.append(images[:1].cpu())
    save_image((images.cpu()+1)/2,out/"gallery.png",nrow=8)
    save_image((torch.cat(snapshots)+1)/2,out/"trajectory.png",nrow=7)
    write_json(out/"generation.json",dict(seed=args.seed,reverse_noise_seed=args.seed+1,
        count=64,sampler="ddpm",sampling_steps=1000,training_step=state["step"],
        trajectory_timesteps=times+[0],manifest_sha256=state["manifest_sha256"],environment=environment()))
