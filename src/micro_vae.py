"""微单元：BUSI mask-conditioned VAE（训练 / 生成 / 审计）。

设计要点
- 只用 BUSI 训练集 517 对图像-掩膜训练；验证集用于重建监控，测试集完全不参与。
- 编码器输入 = 图像 + 掩膜；解码器在每个尺度都接收掩膜，保证生成图像与掩膜几何对齐。
- 损失 = L1 + 0.5*(1-SSIM) + beta*KL（beta 线性 warmup）。
- 生成时从先验采样 z，并使用训练集掩膜（可做几何增强），得到新的图像-掩膜对。
- 审计包括：验证集重建指标、合成样本多样性、到训练/测试集的最近邻距离。

用法:
    python src/micro_vae.py train --epochs 150
    python src/micro_vae.py generate --n 517  --seed 101 --out data/BUSI_synth/synth517
    python src/micro_vae.py generate --n 1034 --seed 202 --out data/BUSI_synth/synth1034
    python src/micro_vae.py audit
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import albumentations as A
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "micro"


def setup_cjk_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "WenQuanYi Zen Hei"):
        if cand in names:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False


setup_cjk_font()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def read_split(split_file):
    items = []
    for line in Path(split_file).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        img_rel, masks_rel = line.split("\t")
        items.append((img_rel, masks_rel))
    return items


def load_mask(data_root, masks_rel) -> np.ndarray:
    masks = []
    for rel in str(masks_rel).split(","):
        masks.append(np.array(Image.open(Path(data_root) / rel).convert("L")))
    mask = np.maximum.reduce(masks) if len(masks) > 1 else masks[0]
    return (mask > 127).astype(np.uint8) * 255


class VAEPairDataset(Dataset):
    """返回 [0,1] 图像与 {0,1} 掩膜（不做 ImageNet 归一化）。"""

    def __init__(self, split_file, data_root, img_size=256, train=True):
        self.data_root = Path(data_root)
        self.items = read_split(split_file)
        ops = [A.Resize(img_size, img_size)]
        if train:
            ops += [
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=20, border_mode=0, p=0.6),
                A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), border_mode=0, p=0.5),
            ]
        ops += [ToTensorV2()]
        self.transform = A.Compose(ops)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_rel, masks_rel = self.items[idx]
        image = np.array(Image.open(self.data_root / img_rel).convert("RGB"))
        mask = load_mask(self.data_root, masks_rel)
        out = self.transform(image=image, mask=mask)
        image_t = out["image"].float() / 255.0  # ToTensorV2 不缩放 uint8
        mask_t = (out["mask"] > 127).float().unsqueeze(0)
        return {"image": image_t, "mask": mask_t, "name": Path(img_rel).stem}


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_ch),
        nn.SiLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_ch),
        nn.SiLU(inplace=True),
    )


class MaskCondVAE(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 32, latent_dim: int = 128):
        super().__init__()
        c = base
        self.in_ch = in_ch
        self.latent_dim = latent_dim
        self.base = base
        # 编码器: 256 -> 16
        self.enc1 = conv_block(in_ch + 1, c)
        self.enc2 = conv_block(c, c * 2)
        self.enc3 = conv_block(c * 2, c * 4)
        self.enc4 = conv_block(c * 4, c * 8)
        self.enc5 = conv_block(c * 8, c * 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc_mu = nn.Linear(c * 8, latent_dim)
        self.fc_logvar = nn.Linear(c * 8, latent_dim)
        # 解码器: 8 -> 256，每个尺度拼接掩膜
        self.fc = nn.Linear(latent_dim, c * 8 * 8 * 8)
        self.dec1 = conv_block(c * 8 + 1, c * 8)
        self.dec2 = conv_block(c * 8 + 1, c * 4)
        self.dec3 = conv_block(c * 4 + 1, c * 2)
        self.dec4 = conv_block(c * 2 + 1, c)
        self.dec5 = conv_block(c + 1, max(c // 2, 8))
        self.out = nn.Sequential(nn.Conv2d(max(c // 2, 8), in_ch, 1), nn.Sigmoid())

    def encode(self, image, mask):
        h = torch.cat([image, mask], dim=1)
        h = self.enc1(h)
        h = self.enc2(F.max_pool2d(h, 2))
        h = self.enc3(F.max_pool2d(h, 2))
        h = self.enc4(F.max_pool2d(h, 2))
        h = self.enc5(F.max_pool2d(h, 2))
        h = self.pool(h).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z, mask):
        c = self.base
        h = self.fc(z).view(-1, c * 8, 8, 8)
        for dec in (self.dec1, self.dec2, self.dec3, self.dec4, self.dec5):
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            m = F.interpolate(mask, size=h.shape[-2:], mode="nearest")
            h = dec(torch.cat([h, m], dim=1))
        return self.out(h)

    def forward(self, image, mask, deterministic=False):
        mu, logvar = self.encode(image, mask)
        if deterministic:
            z = mu
        else:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, mask), mu, logvar


# ---------------------------------------------------------------------------
# SSIM / 指标
# ---------------------------------------------------------------------------
def gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).expand(channels, 1, window_size, window_size)
    return window.contiguous().to(dtype=dtype)


def ssim_per_image(x, y, window_size=11, sigma=1.5):
    """返回逐图 SSIM，形状 (B,)。输入 [0,1]。"""
    c = x.shape[1]
    window = gaussian_window(window_size, sigma, c, x.device, x.dtype)
    pad = window_size // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=c)
    mu_y = F.conv2d(y, window, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sx = F.conv2d(x * x, window, padding=pad, groups=c) - mu_x2
    sy = F.conv2d(y * y, window, padding=pad, groups=c) - mu_y2
    sxy = F.conv2d(x * y, window, padding=pad, groups=c) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sxy + c2)) / ((mu_x2 + mu_y2 + c1) * (sx + sy + c2))
    return ssim_map.mean(dim=(1, 2, 3))


def psnr_per_image(x, y):
    mse = ((x - y) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def plot_training(rows, save_path: Path):
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, [r["train_loss"] for r in rows], label="train total")
    axes[0].plot(epochs, [r["train_l1"] for r in rows], label="train L1")
    axes[0].plot(epochs, [r["val_l1"] for r in rows], label="val L1")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("VAE 损失")
    axes[0].legend(fontsize=8)
    axes[1].plot(epochs, [r["val_ssim"] for r in rows], color="#6B8E7B")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val SSIM")
    axes[1].set_title("验证集重建 SSIM")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    set_seed(args.seed)
    out = Path(args.out_dir)
    for sub in ("checkpoints", "logs", "figures", "metrics"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    train_ds = VAEPairDataset(DATA / "splits" / "busi_train.txt", args.data_root, args.img_size, train=True)
    val_ds = VAEPairDataset(DATA / "splits" / "busi_val.txt", args.data_root, args.img_size, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = MaskCondVAE(base=args.base, latent_dim=args.latent_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"== VAE 训练 == 设备 {device} | 参数量 {n_params/1e6:.2f}M | "
          f"训练 {len(train_ds)} | 验证 {len(val_ds)}")
    rows = []
    best_l1, best_epoch, no_improve = float("inf"), -1, 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        beta = args.beta * min(1.0, epoch / max(args.beta_warmup, 1))
        sums = {"loss": 0.0, "l1": 0.0, "ssim": 0.0, "kl": 0.0}
        n_batches = 0
        te = time.time()
        for bi, batch in enumerate(train_loader):
            if args.max_batches and bi >= args.max_batches:
                break
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                recon, mu, logvar = model(image, mask, deterministic=False)
            # 损失在 float32 下计算，避免 AMP 数值问题
            recon_f, image_f = recon.float(), image.float()
            l1 = (recon_f - image_f).abs().mean()
            ssim_val = ssim_per_image(recon_f, image_f).mean()
            ssim_loss = 1.0 - ssim_val
            kl = -0.5 * torch.mean(1 + logvar.float() - mu.float().pow(2) - logvar.float().exp())
            loss = l1 + 0.5 * ssim_loss + beta * kl
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sums["loss"] += float(loss.detach())
            sums["l1"] += float(l1.detach())
            sums["ssim"] += float(ssim_val.detach())
            sums["kl"] += float(kl.detach())
            n_batches += 1
        scheduler.step()

        # 验证
        model.eval()
        val_l1, val_ssim, val_n = 0.0, 0.0, 0
        with torch.no_grad():
            for bi, batch in enumerate(val_loader):
                if args.max_batches and bi >= args.max_batches:
                    break
                image = batch["image"].to(device)
                mask = batch["mask"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    recon, _, _ = model(image, mask, deterministic=True)
                recon_f, image_f = recon.float(), image.float()
                val_l1 += float((recon_f - image_f).abs().mean())
                val_ssim += float(ssim_per_image(recon_f, image_f).mean())
                val_n += 1
        val_l1 /= max(val_n, 1)
        val_ssim /= max(val_n, 1)
        sec = time.time() - te
        row = {
            "epoch": epoch,
            "train_loss": sums["loss"] / max(n_batches, 1),
            "train_l1": sums["l1"] / max(n_batches, 1),
            "train_ssim": sums["ssim"] / max(n_batches, 1),
            "train_kl": sums["kl"] / max(n_batches, 1),
            "val_l1": val_l1,
            "val_ssim": val_ssim,
            "beta": beta,
            "sec": round(sec, 1),
        }
        rows.append(row)
        marker = ""
        if val_l1 < best_l1:
            best_l1, best_epoch, no_improve = val_l1, epoch, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch,
                        "val_l1": val_l1, "val_ssim": val_ssim},
                       out / "checkpoints" / "vae_busi_best.pth")
            marker = " *best"
        else:
            no_improve += 1
        print(f"epoch {epoch:3d}/{args.epochs} | loss {row['train_loss']:.4f} | "
              f"L1 {row['train_l1']:.4f} | KL {row['train_kl']:.2f} | "
              f"val L1 {val_l1:.4f} | val SSIM {val_ssim:.4f} | {sec:.1f}s{marker}")
        if no_improve >= args.patience:
            print(f"验证 L1 连续 {args.patience} 轮无提升，提前停止（best epoch {best_epoch}）")
            break

    with open(out / "logs" / "vae_busi.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    plot_training(rows, out / "figures" / "vae_training.png")
    print(f"训练完成: best val L1 {best_l1:.4f} (epoch {best_epoch}) | "
          f"总耗时 {(time.time()-t0)/60:.1f} 分钟")


# ---------------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------------
def load_vae(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    model = MaskCondVAE(base=a.get("base", 32), latent_dim=a.get("latent_dim", 128))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), a


def generate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    model, _ = load_vae(Path(args.out_dir) / "checkpoints" / "vae_busi_best.pth", device)
    items = read_split(DATA / "splits" / "busi_train.txt")  # 只用训练集掩膜
    out_dir = Path(args.out)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    # 清空旧文件，保证可重复运行
    for sub in ("images", "masks"):
        for p in (out_dir / sub).glob("*.png"):
            p.unlink()

    aug = A.Compose([
        A.Resize(args.img_size, args.img_size),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, border_mode=0, p=0.7),
        A.Affine(scale=(0.85, 1.15), translate_percent=(-0.08, 0.08), border_mode=0, p=0.6),
    ])

    meta_rows = []
    batch_masks, batch_srcs = [], []
    n_done = 0
    t0 = time.time()
    with torch.no_grad():
        for i in range(args.n):
            src_idx = int(torch.randint(0, len(items), (1,)).item())
            src_name = Path(items[src_idx][0]).stem
            mask = load_mask(args.data_root, items[src_idx][1])
            dummy = np.repeat(mask[..., None], 3, axis=2)
            out = aug(image=dummy, mask=mask)
            m = (out["mask"] > 127).astype(np.uint8)
            batch_masks.append(torch.from_numpy(m).float().unsqueeze(0))
            batch_srcs.append(src_name)
            if len(batch_masks) == args.gen_batch or i == args.n - 1:
                masks_t = torch.stack(batch_masks, 0).to(device)  # B,1,H,W (0/1)
                z = torch.randn(masks_t.shape[0], model.latent_dim, device=device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    imgs = model.decode(z, masks_t)
                imgs = imgs.float().cpu().numpy()
                masks_np = masks_t.cpu().numpy()
                for j in range(len(batch_masks)):
                    idx = n_done + j
                    name = f"synth_{args.seed}_{idx:05d}"
                    img_u8 = np.clip(imgs[j].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
                    Image.fromarray(img_u8).save(out_dir / "images" / f"{name}.png")
                    mask_u8 = (masks_np[j, 0] > 0.5).astype(np.uint8) * 255
                    Image.fromarray(mask_u8).save(out_dir / "masks" / f"{name}.png")
                    meta_rows.append({"name": name, "source_mask": batch_srcs[j],
                                      "area_frac": round(float(mask_u8.mean() / 255), 6)})
                n_done += len(batch_masks)
                batch_masks, batch_srcs = [], []
    with open(out_dir / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "source_mask", "area_frac"])
        writer.writeheader()
        writer.writerows(meta_rows)
    print(f"生成完成: {n_done} 对 -> {out_dir} ({time.time()-t0:.1f}s)")


# ---------------------------------------------------------------------------
# 审计
# ---------------------------------------------------------------------------
def audit(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    model, _ = load_vae(out / "checkpoints" / "vae_busi_best.pth", device)
    res = {}

    # 1) 验证集重建
    ds = VAEPairDataset(DATA / "splits" / "busi_val.txt", args.data_root, args.img_size, train=False)
    loader = DataLoader(ds, batch_size=args.gen_batch, shuffle=False, num_workers=args.num_workers)
    ssims, psnrs, l1s, examples = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                recon, _, _ = model(image, mask, deterministic=True)
            recon = recon.float()
            ssims += ssim_per_image(recon, image).cpu().tolist()
            psnrs += psnr_per_image(recon, image).cpu().tolist()
            l1s += (recon - image).abs().mean(dim=(1, 2, 3)).cpu().tolist()
            if len(examples) < 6:
                for k in range(min(image.shape[0], 6 - len(examples))):
                    examples.append((image[k].cpu(), recon[k].cpu(), mask[k].cpu()))
    res["reconstruction"] = {
        "n": len(ssims),
        "ssim_mean": float(np.mean(ssims)), "ssim_std": float(np.std(ssims, ddof=1)),
        "psnr_mean": float(np.mean(psnrs)), "psnr_std": float(np.std(psnrs, ddof=1)),
        "l1_mean": float(np.mean(l1s)), "l1_std": float(np.std(l1s, ddof=1)),
    }

    # 重建图
    n = min(6, len(examples))
    fig, axes = plt.subplots(n, 3, figsize=(8, 2.6 * n))
    if n == 1:
        axes = np.array([axes])
    for r in range(n):
        im, rc, mk = examples[r]
        for c, (arr, title) in enumerate([(im, "真实"), (rc, "重建"), (mk.expand(3, -1, -1), "掩膜")]):
            axes[r][c].imshow(arr.permute(1, 2, 0).numpy(), cmap=None if c < 2 else "gray")
            axes[r][c].set_title(title if r == 0 else "", fontsize=9)
            axes[r][c].axis("off")
    fig.tight_layout()
    fig.savefig(out / "figures" / "vae_reconstructions.png", dpi=150)
    plt.close(fig)

    # 2) 合成样本网格（掩膜 / 合成图）
    synth_dirs = sorted(DATA.glob("BUSI_synth/synth*"))
    grid_imgs = []
    for sd in synth_dirs:
        for p in sorted((sd / "images").glob("*.png"))[:3]:
            m = sd / "masks" / p.name
            grid_imgs.append((np.array(Image.open(m).convert("L")),
                              np.array(Image.open(p).convert("RGB"))))
            if len(grid_imgs) >= 6:
                break
        if len(grid_imgs) >= 6:
            break
    if grid_imgs:
        fig, axes = plt.subplots(2, len(grid_imgs), figsize=(2.4 * len(grid_imgs), 5))
        for c, (m, im) in enumerate(grid_imgs):
            axes[0][c].imshow(m, cmap="gray")
            axes[0][c].set_title("合成掩膜" if c == 0 else "", fontsize=9)
            axes[0][c].axis("off")
            axes[1][c].imshow(im)
            axes[1][c].set_title("合成图像" if c == 0 else "", fontsize=9)
            axes[1][c].axis("off")
        fig.tight_layout()
        fig.savefig(out / "figures" / "vae_samples.png", dpi=150)
        plt.close(fig)

    # 3) 最近邻 / 多样性审计
    def load_gray(path, size=64):
        return np.array(Image.open(path).convert("L").resize((size, size))).astype(np.float32) / 255.0

    train_items = read_split(DATA / "splits" / "busi_train.txt")
    test_items = read_split(DATA / "splits" / "busi_test.txt")
    train_paths = [DATA / it[0] for it in train_items]
    test_paths = [DATA / it[0] for it in test_items]

    synth_paths = []
    for sd in synth_dirs:
        synth_paths += sorted((sd / "images").glob("*.png"))
    synth_paths = synth_paths[:args.audit_n]
    if synth_paths:
        ref = np.stack([load_gray(p) for p in train_paths + test_paths], 0).reshape(-1, 64 * 64)
        syn = np.stack([load_gray(p) for p in synth_paths], 0).reshape(-1, 64 * 64)
        # L2 距离矩阵: (n_syn, n_ref)
        d2 = (syn ** 2).sum(1)[:, None] + (ref ** 2).sum(1)[None, :] - 2 * syn @ ref.T
        d2 = np.maximum(d2, 0)
        n_train = len(train_paths)
        nn_train = np.sqrt(d2[:, :n_train].min(1))
        nn_test = np.sqrt(d2[:, n_train:].min(1))
        # 对最近邻计算 256x256 SSIM，确认不是近复制
        train_nn_idx = d2[:, :n_train].argmin(1)
        test_nn_idx = d2[:, n_train:].argmin(1)
        def ssim_pair(a_path, b_path):
            a = np.array(Image.open(a_path).convert("RGB").resize((256, 256))).astype(np.float32) / 255.0
            b = np.array(Image.open(b_path).convert("RGB").resize((256, 256))).astype(np.float32) / 255.0
            ta = torch.from_numpy(a).permute(2, 0, 1)[None].to(device)
            tb = torch.from_numpy(b).permute(2, 0, 1)[None].to(device)
            with torch.no_grad():
                return float(ssim_per_image(ta, tb).item())
        ssim_train = [ssim_pair(p, train_paths[i]) for p, i in zip(synth_paths, train_nn_idx)]
        ssim_test = [ssim_pair(p, test_paths[i]) for p, i in zip(synth_paths, test_nn_idx)]
        # 多样性：随机 64 张两两 L2
        rng = np.random.default_rng(args.seed)
        k = min(64, len(synth_paths))
        sel = rng.choice(len(synth_paths), size=k, replace=False)
        sub = syn[sel]
        pd = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))
        iu = np.triu_indices(k, 1)
        res["synthetic"] = {
            "n_audited": len(synth_paths),
            "nn_train_l2_mean": float(nn_train.mean()), "nn_train_l2_max": float(nn_train.max()),
            "nn_test_l2_mean": float(nn_test.mean()), "nn_test_l2_min": float(nn_test.min()),
            "nn_train_ssim_mean": float(np.mean(ssim_train)), "nn_train_ssim_max": float(np.max(ssim_train)),
            "nn_test_ssim_mean": float(np.mean(ssim_test)), "nn_test_ssim_max": float(np.max(ssim_test)),
            "pairwise_l2_mean": float(pd[iu].mean()), "pairwise_l2_min": float(pd[iu].min()),
            "gray_mean": float(syn.mean()), "train_gray_mean": float(ref[:n_train].mean()),
        }
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        axes[0].hist(nn_train, bins=20, alpha=0.7, label="到训练集最近邻", color="#6B8E7B")
        axes[0].hist(nn_test, bins=20, alpha=0.7, label="到测试集最近邻", color="#B08A8A")
        axes[0].set_xlabel("L2 距离 (64×64 灰度)")
        axes[0].set_ylabel("合成样本数")
        axes[0].set_title("最近邻距离")
        axes[0].legend(fontsize=8)
        axes[1].hist(ssim_train, bins=20, alpha=0.7, label="到训练集", color="#6B8E7B")
        axes[1].hist(ssim_test, bins=20, alpha=0.7, label="到测试集", color="#B08A8A")
        axes[1].set_xlabel("最近邻 SSIM (256×256)")
        axes[1].set_title("最近邻相似度（泄漏审计）")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "figures" / "vae_leakage_audit.png", dpi=150)
        plt.close(fig)

    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / "vae_audit.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "generate", "audit"])
    ap.add_argument("--data-root", default=str(DATA))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--latent-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--beta-warmup", type=int, default=20)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=0, help="调试用")
    ap.add_argument("--n", type=int, default=517)
    ap.add_argument("--out", default="data/BUSI_synth/synth517")
    ap.add_argument("--audit-n", type=int, default=128)
    args = ap.parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "generate":
        generate(args)
    else:
        audit(args)


if __name__ == "__main__":
    main()
