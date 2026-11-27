"""U-Net 与 Attention U-Net 实现。

两个模型共用完全相同的编码器/解码器结构，唯一区别是 Attention U-Net 在
跳跃连接处加入了 Attention Gate，从而保证对比实验的公平性。

参考文献:
- Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image
  Segmentation", MICCAI 2015.
- Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas",
  arXiv:1804.03999, 2018.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate(nn.Module):
    """Oktay et al. (2018) 注意力门控。

    g: 解码器上采样后的门控信号, 形状 (B, f_g, H, W)
    x: 编码器跳跃连接特征,   形状 (B, f_l, H, W)
    输出: 逐像素加权后的 x（权重 alpha 由 g 与 x 共同决定）
    """

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(f_g, f_int, kernel_size=1), nn.BatchNorm2d(f_int))
        self.w_x = nn.Sequential(nn.Conv2d(f_l, f_int, kernel_size=1), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1), nn.BatchNorm2d(1), nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(self.relu(self.w_g(g) + self.w_x(x)))
        return x * alpha


class UpBlock(nn.Module):
    """上采样 -> [可选] 注意力门控 -> 与编码器特征拼接 -> DoubleConv"""

    def __init__(self, in_ch: int, sk_ch: int, out_ch: int, use_attention: bool):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, sk_ch, kernel_size=2, stride=2)
        self.use_attention = use_attention
        if use_attention:
            self.att = AttentionGate(f_g=sk_ch, f_l=sk_ch, f_int=max(sk_ch // 2, 1))
        self.conv = DoubleConv(sk_ch * 2, out_ch)

    def forward(self, x_dec: torch.Tensor, x_enc: torch.Tensor) -> torch.Tensor:
        x_dec = self.up(x_dec)
        # 输入尺寸不是 2 的幂时，上采样结果可能与编码器特征差一个像素，这里对齐
        if x_dec.shape[2:] != x_enc.shape[2:]:
            x_dec = F.interpolate(
                x_dec, size=x_enc.shape[2:], mode="bilinear", align_corners=False
            )
        if self.use_attention:
            x_enc = self.att(g=x_dec, x=x_enc)
        return self.conv(torch.cat([x_enc, x_dec], dim=1))


def build_2d_sincos_pos_embed(height: int, width: int, dim: int) -> torch.Tensor:
    """生成固定 2D 正弦位置编码，返回 (height*width, dim)。

    将 dim 平均分成 4 组，分别编码 x/y 方向的 sin/cos；dim 需能被 4 整除。
    """
    if dim % 4 != 0:
        raise ValueError(f"d_model 必须能被 4 整除，当前为 {dim}")
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (omega / max(quarter - 1, 1)))
    out_x = grid_x.reshape(-1, 1) * omega.reshape(1, -1)
    out_y = grid_y.reshape(-1, 1) * omega.reshape(1, -1)
    emb = torch.cat([out_x.sin(), out_x.cos(), out_y.sin(), out_y.cos()], dim=1)
    return emb  # (H*W, dim)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder 块，可选返回注意力权重。"""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        h = self.norm1(x)
        attn_out, attn_w = self.attn(
            h, h, h, need_weights=need_weights, average_attn_weights=True
        )
        x = x + self.dropout(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_w


class TransformerBottleneck(nn.Module):
    """在 U-Net 1/16 瓶颈上做全局自注意力的残差分支。

    输入 (B, channels, H, W) -> 展平为 H*W 个 token -> Transformer Encoder
    -> 还原并投影回 channels -> 与输入残差相加。256 输入时 H*W=256。
    """

    def __init__(
        self,
        channels: int = 1024,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        use_pos: bool = True,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model({d_model}) 必须能被 nhead({nhead}) 整除")
        self.channels = channels
        self.d_model = d_model
        self.use_pos = use_pos
        self.proj_in = nn.Conv2d(channels, d_model, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.proj_out = nn.Conv2d(d_model, channels, kernel_size=1)
        # 小方差初始化输出投影，避免训练初期残差分支扰动过大
        nn.init.trunc_normal_(self.proj_out.weight, std=0.02)
        nn.init.zeros_(self.proj_out.bias)
        self.capture_attn = False
        self.last_attn = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c != self.channels:
            raise ValueError(f"期望 {self.channels} 通道，实际 {c}")
        y = self.proj_in(x)
        y = y.flatten(2).transpose(1, 2)  # (B, H*W, d_model)
        if self.use_pos:
            pos = build_2d_sincos_pos_embed(h, w, self.d_model).to(
                dtype=y.dtype, device=y.device
            )
            y = y + pos.unsqueeze(0)
        self.last_attn = []
        for block in self.blocks:
            y, attn_w = block(y, need_weights=self.capture_attn)
            if self.capture_attn and attn_w is not None:
                self.last_attn.append(attn_w.detach().float().cpu())
        y = self.norm(y)
        y = y.transpose(1, 2).reshape(b, self.d_model, h, w)
        return x + self.proj_out(y)


class ConvCapacityBottleneck(nn.Module):
    """参数匹配的卷积瓶颈对照。

    用若干 1x1 -> 3x3 -> 1x1 的残差卷积块近似 Transformer 瓶颈的参数量，
    用于区分“全局注意力”与“单纯增加参数/深度”的贡献。
    """

    def __init__(
        self,
        channels: int = 1024,
        mid_channels: int = 192,
        num_blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        blocks = []
        for _ in range(num_blocks):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(channels, mid_channels, 1, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(mid_channels, channels, 1, bias=False),
                    nn.BatchNorm2d(channels),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for block in self.blocks:
            y = self.relu(y + block(y))
        return self.dropout(y)


class UNet(nn.Module):
    """经典 U-Net。use_attention=True 时即 Attention U-Net（其余结构完全相同）。

    bottleneck="transformer" 时在 1/16 瓶颈插入 Transformer Encoder 残差分支；
    bottleneck="conv_capacity" 时为参数量匹配的卷积对照。
    """

    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 1,
        base: int = 64,
        use_attention: bool = False,
        bottleneck: str = "conv",
        bottleneck_kwargs: dict | None = None,
    ):
        super().__init__()
        c = base
        self.inc = DoubleConv(in_ch, c)                                        # 1/1
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c, c * 2))      # 1/2
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c * 2, c * 4))  # 1/4
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c * 4, c * 8))  # 1/8
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c * 8, c * 16)) # 1/16 瓶颈
        self.up1 = UpBlock(c * 16, c * 8, c * 8, use_attention)
        self.up2 = UpBlock(c * 8, c * 4, c * 4, use_attention)
        self.up3 = UpBlock(c * 4, c * 2, c * 2, use_attention)
        self.up4 = UpBlock(c * 2, c, c, use_attention)
        self.out_conv = nn.Conv2d(c, out_ch, kernel_size=1)

        self.bottleneck_type = bottleneck
        kwargs = dict(bottleneck_kwargs or {})
        if bottleneck == "transformer":
            self.bottleneck = TransformerBottleneck(channels=c * 16, **kwargs)
        elif bottleneck == "conv_capacity":
            kwargs.setdefault("mid_channels", max((c * 16) * 3 // 16, 32))
            self.bottleneck = ConvCapacityBottleneck(channels=c * 16, **kwargs)
        elif bottleneck in ("conv", "none", None):
            self.bottleneck = nn.Identity()
        else:
            raise ValueError(f"未知瓶颈类型: {bottleneck}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(self.down4(x4))
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.out_conv(x)  # 输出 logits，损失函数内部再做 sigmoid


def build_model(
    name: str,
    in_ch: int = 3,
    out_ch: int = 1,
    base: int = 64,
    **kwargs,
) -> nn.Module:
    """按名称构建模型。

    - unet / attunet: 原有 CNN 基线
    - tunet: U-Net + Transformer Encoder 瓶颈残差分支
    - convcap: U-Net + 参数匹配卷积瓶颈对照
    """
    if name == "unet":
        return UNet(in_ch, out_ch, base, use_attention=False)
    if name == "attunet":
        return UNet(in_ch, out_ch, base, use_attention=True)
    if name == "tunet":
        tf_kwargs = dict(
            d_model=kwargs.get("tf_dim", 256),
            nhead=kwargs.get("tf_heads", 4),
            num_layers=kwargs.get("tf_layers", 2),
            dim_feedforward=kwargs.get("tf_ff", 512),
            dropout=kwargs.get("tf_dropout", 0.1),
            use_pos=kwargs.get("tf_pos", True),
        )
        return UNet(
            in_ch,
            out_ch,
            base,
            use_attention=False,
            bottleneck="transformer",
            bottleneck_kwargs=tf_kwargs,
        )
    if name == "convcap":
        cap_kwargs = dict(
            mid_channels=kwargs.get("convcap_mid", 204),
            num_blocks=kwargs.get("convcap_blocks", 2),
            dropout=kwargs.get("tf_dropout", 0.1),
        )
        return UNet(
            in_ch,
            out_ch,
            base,
            use_attention=False,
            bottleneck="conv_capacity",
            bottleneck_kwargs=cap_kwargs,
        )
    raise ValueError(f"未知模型名称: {name}")


def build_model_from_args(targs: dict) -> nn.Module:
    """根据 checkpoint 中保存的 args 重建模型（供评估/分析脚本复用）。"""
    return build_model(
        targs["model"],
        in_ch=targs.get("in_ch", 3),
        out_ch=targs.get("out_ch", 1),
        base=targs.get("base", 64),
        tf_layers=targs.get("tf_layers", 2),
        tf_dim=targs.get("tf_dim", 256),
        tf_heads=targs.get("tf_heads", 4),
        tf_ff=targs.get("tf_ff", 512),
        tf_dropout=targs.get("tf_dropout", 0.1),
        tf_pos=not targs.get("no_pos_enc", False),
        convcap_blocks=targs.get("convcap_blocks", 2),
        convcap_mid=targs.get("convcap_mid", 204),
    )


if __name__ == "__main__":
    # 自检：参数量与输出尺寸
    for n in ("unet", "attunet", "tunet", "convcap"):
        m = build_model(n)
        num = sum(p.numel() for p in m.parameters())
        print(f"{n:8s} {num/1e6:.2f} M 参数")
    x = torch.randn(2, 3, 256, 256)
    for n in ("unet", "attunet", "tunet", "convcap"):
        with torch.no_grad():
            y = build_model(n)(x)
        print(f"{n:8s} 输入 {tuple(x.shape)} -> 输出 {tuple(y.shape)}")
