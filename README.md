# TCLNet

PyTorch implementation of **Temporal Complementary Learning for Video Person Re-Identification** (ECCV 2020).

## Model weights

| Dataset | Checkpoint |
|---|---|
| MARS | [tclnet_mars_ep150.pth.tar](https://github.com/SimleHeart/TCLNet/releases/download/v1.0.0/tclnet_mars_ep150.pth.tar) |

Place the checkpoint in `weights/`. Verify the file with
`sha256sum -c weights/SHA256SUMS`.

## Setup

Use Python 3.10 and install PyTorch 2.5.1 and torchvision 0.20.1 for your CUDA
environment. Install the remaining dependencies with
`pip install -r requirements.txt`.

Prepare the MARS `bbox_train/` and `bbox_test/` directories. Put the dataset
metadata in `info/` and pass its location with `--info`. The source archive
contains code and configuration. Dataset images and metadata are obtained
separately. [MARS metadata](https://github.com/liangzheng06/MARS-evaluation/tree/master/info)

## Evaluation

Run from the repository root. Select GPU IDs for your machine.

```bash
python main.py --arch tclnet --dataset mars \
  --root datasets/MARS-v160809 --info datasets/MARS-v160809/info \
  --gpu_devices 0,1 --evaluate --all_frames --seq_len 4 \
  --resume weights/tclnet_mars_ep150.pth.tar --save_dir runs/mars_ep150_eval
```

## Training

```bash
python main.py --arch tclnet --dataset mars \
  --root datasets/MARS-v160809 --info datasets/MARS-v160809/info \
  --gpu_devices 0,1 --train_batch 64 --margin 0.4 --seq_len 4 \
  --max_epoch 160 --eval_step 10 --sampled_frames --save_dir runs/mars
```

Each branch has its own identity classifier and cross-entropy loss. A single
batch-hard triplet loss operates on their concatenated embeddings.

## Citation

```bibtex
@inproceedings{hou2020tclnet,
  author = {Hou, Ruibing and Chang, Hong and Ma, Bingpeng and Shan, Shiguang and Chen, Xilin},
  title = {Temporal Complementary Learning for Video Person Re-Identification},
  booktitle = {ECCV},
  year = {2020}
}
```

## Checkpoint policy

The trainer keeps numbered checkpoints and updates `last.pth.tar` at each
scheduled save, including the final epoch. Evaluation with `--evaluate`
loads `last.pth.tar` from the run directory unless you specify `--resume`.
Test metrics are for reporting only. They do not determine which weights are saved.
