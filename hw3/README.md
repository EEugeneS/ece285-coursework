# Homework 3: Histopathology DDPM

Train an unconditional 64x64 RGB diffusion model from scratch on the 5,179-image
Histopathology collection in Kaggle `rushilprajapati/data-final`, version 1.
The report describes the model, settings, results, and limitations.

## Run on DSMLP

Use the ECE285 environment with one GPU. The original download is about 2.5 GB;
only Histopathology images are used.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python prepare_data.py
python train.py --validate-fid

python evaluate.py --checkpoint runs/ddpm_seed285/best.pt \
  --output runs/ddpm_seed285/test-ddpm1000.json --method ddpm --steps 1000
python evaluate.py --checkpoint runs/ddpm_seed285/best.pt \
  --output runs/ddpm_seed285/test-ddim50.json --method ddim --steps 50
python evaluate.py --checkpoint runs/ddpm_seed285/best.pt \
  --output runs/ddpm_seed285/test-ddim100.json --method ddim --steps 100
python plot_results.py
python generate.py --checkpoint runs/ddpm_seed285/best.pt
```

Defaults: 20,000 steps, batch 64, AdamW learning rate 0.0002, EMA decay 0.999,
seed 285, linear 1,000-step noise schedule. Training samples images with
replacement and random horizontal/vertical flips. A 6,000-second wall limit is
available for interrupted sessions; increase `--max-seconds` if necessary.
Use a new output directory for a fresh run, or resume with
`--resume runs/ddpm_seed285/latest.pt`.
GPU and library changes can affect exact numerical reproducibility.

After pixel deduplication, a fixed split keeps filename variants together:
3,679 training / 500 validation / 1,000 test images. These groups are not verified
patient or slide identities. Minimum validation tutorial FID using DDIM-50
selects the EMA checkpoint at 5,000-step intervals. Test sampling uses seed 2027,
distinct from validation seed 2026; all samplers share initial Gaussian noise.

FID/IS follow the assigned Ignite tutorial with Ignite 0.5.3's 1,000-dimensional
Inception softmax outputs. This tutorial FID differs from standard pool3 FID.
Real and generated RGB images use [0,1] tensors, PIL uint8 conversion, and
bilinear 299px resizing. Evaluation also saves generated grids, arrays, and a
denoising trajectory. Versions, splits, and numeric results are recorded;
dataset images and checkpoints are excluded from Git.
Saved curves can be rebuilt without training:
`python plot_results.py recorded_results/ddpm_seed285`.

Methods: [DDPM](https://arxiv.org/abs/2006.11239),
[DDIM](https://arxiv.org/abs/2010.02502), and the assigned
[Ignite evaluation tutorial](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/).
