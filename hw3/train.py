"""Train an unconditional DDPM from scratch with exact optimizer/RNG resume."""
import argparse
import copy
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import Histopathology, manifest_digest
from diffusion import Diffusion
from models import UNet
from utils import environment, save_checkpoint, seed_everything, write_json


@torch.no_grad()
def validation_loss(model, data, diffusion, device):
    generator = torch.Generator().manual_seed(10285)
    t = torch.randint(diffusion.timesteps, (len(data),), generator=generator)
    noise = torch.randn(data.shape, generator=generator)
    total = 0.
    model.eval()
    for start in range(0,len(data),64):
        clean = data[start:start+64].to(device)
        timesteps, epsilon = t[start:start+64].to(device), noise[start:start+64].to(device)
        noisy = diffusion.add_noise(clean,timesteps,epsilon)
        with torch.autocast(device_type=device,enabled=device=="cuda"):
            prediction = model(noisy,timesteps)
        total += F.mse_loss(prediction.float(),epsilon).item()*len(clean)
    return total / len(data)


def train(args):
    torch.set_num_threads(2)
    seed_everything(args.seed)
    out = Path(args.out)
    if out.exists() and not args.resume:
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    config = vars(args).copy()
    config.pop("resume")
    write_json(out / "config.json",config)
    write_json(out / "environment.json",environment())
    train_set, val_set = Histopathology(args.data_root,"train"), Histopathology(args.data_root,"val")
    # The small processed dataset fits in CPU RAM. Sampling is with replacement.
    train_images = torch.stack([train_set[i] for i in range(len(train_set))])
    val_images = torch.stack([val_set[i] for i in range(len(val_set))])
    model = UNet(args.width).to(args.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = Diffusion(args.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.999),weight_decay=.0001)
    scaler = torch.cuda.amp.GradScaler(enabled=args.device=="cuda")
    batch_rng = torch.Generator().manual_seed(args.seed+1)
    digest = manifest_digest(args.data_root)
    history, first, best, best_val_fid = [], 1, float("inf"), float("inf")
    cumulative_seconds = 0.
    if args.resume:
        state = torch.load(args.resume,map_location="cpu",weights_only=False)
        if state["manifest_sha256"] != digest:
            raise ValueError("Resume split differs")
        for key in ("width","lr","batch_size","seed","ema_decay"):
            if state["config"][key] != config[key]:
                raise ValueError(f"Resume configuration differs: {key}")
        model.load_state_dict(state["model"]); ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"]); scaler.load_state_dict(state["scaler"])
        history, first, best = state["history"],state["step"]+1,state["best_loss"]
        best_val_fid = state.get("best_val_fid",float("inf"))
        cumulative_seconds = state["training_seconds"]
        torch.set_rng_state(state["torch_rng"])
        if args.device=="cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        batch_rng.set_state(state["batch_rng"])
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
    print(dict(parameters=sum(p.numel() for p in model.parameters()),train=len(train_set),val=len(val_set)),flush=True)
    began = time.monotonic()
    loss_sum, loss_count, train_seconds = 0.,0,0.
    evaluator = None
    for step in range(first,args.steps+1):
        started = time.monotonic()
        model.train()
        indices = torch.randint(len(train_images),(args.batch_size,),generator=batch_rng)
        clean = train_images[indices].to(args.device)
        for dimension in (-1,-2):
            mask = torch.rand(len(clean),device=args.device) < .5
            clean[mask] = clean[mask].flip(dimension)
        t = torch.randint(1000,(len(clean),),device=args.device)
        epsilon = torch.randn_like(clean)
        noisy = diffusion.add_noise(clean,t,epsilon)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=args.device,enabled=args.device=="cuda"):
            prediction = model(noisy,t)
            loss = F.mse_loss(prediction.float(),epsilon)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite diffusion training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer); scaler.update()
        with torch.no_grad():
            for average,current in zip(ema.parameters(),model.parameters()):
                average.lerp_(current,1-args.ema_decay)
        value = loss.item()
        train_seconds += time.monotonic()-started
        loss_sum += value; loss_count += 1
        if step % 100 == 0:
            history.append(dict(step=step,train_loss=loss_sum/loss_count,
                                training_seconds=cumulative_seconds+train_seconds))
            print(history[-1],flush=True)
            loss_sum,loss_count=0.,0
        end = step == args.steps or time.monotonic()-began >= args.max_seconds
        if step % args.save_every == 0 or end:
            val = validation_loss(ema,val_images,diffusion,args.device)
            row = dict(step=step,val_loss=val,training_seconds=cumulative_seconds+train_seconds)
            improved = val < best
            best = min(best,val)
            if args.validate_fid and (step % args.fid_every == 0 or end):
                from evaluate import Evaluator
                if evaluator is None:
                    evaluator=Evaluator(args.data_root,args.device,args.batch_size)
                metrics=evaluator.compute(ema,"val","ddim",50,2026,out/f"validation-{step}.json")
                write_json(out/f"validation-{step}.json",metrics)
                row["val_fid"]=metrics["fid"]
                fid_improved = metrics["fid"] < best_val_fid
                best_val_fid=min(best_val_fid,metrics["fid"])
            else:
                fid_improved=False
            history.append(row)
            print(row,flush=True)
            state=dict(config=config,step=step,model=model.state_dict(),ema=ema.state_dict(),
                       optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,
                       best_loss=best,best_val_fid=best_val_fid,manifest_sha256=digest,
                       training_seconds=cumulative_seconds+train_seconds,
                       torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if args.device=="cuda" else [],
                       batch_rng=batch_rng.get_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state())
            save_checkpoint(out/"latest.pt",state)
            if improved:
                save_checkpoint(out/"best-loss.pt",state)
            if fid_improved:
                save_checkpoint(out/"best.pt",state)
            write_json(out/"history.json",history)
        if end:
            write_json(out/"completed.json",dict(step=step,training_seconds=cumulative_seconds+train_seconds,
                       wall_seconds=time.monotonic()-began,reason="steps" if step==args.steps else "time_budget"))
            break


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",default="data/histopathology")
    p.add_argument("--out",default="runs/ddpm_seed285")
    p.add_argument("--steps",type=int,default=20000)
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--lr",type=float,default=.0002)
    p.add_argument("--ema-decay",type=float,default=.999)
    p.add_argument("--seed",type=int,default=285)
    p.add_argument("--save-every",type=int,default=1000)
    p.add_argument("--fid-every",type=int,default=5000)
    p.add_argument("--validate-fid",action="store_true")
    p.add_argument("--max-seconds",type=float,default=6000)
    p.add_argument("--resume")
    p.add_argument("--device",default="cuda")
    train(p.parse_args())
