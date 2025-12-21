import copy
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_layer(layer: nn.Module) -> None:
    nn.init.xavier_uniform_(layer.weight)

    if hasattr(layer, "bias"):
        if layer.bias is not None:
            layer.bias.data.fill_(0.0)


def init_bn(bn: nn.Module) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )

        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.init_weight()

    def init_weight(self) -> None:
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, input: torch.Tensor, pool_size: Tuple[int, int] = (2, 2), pool_type: str = "avg") -> torch.Tensor:
        x = input
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))

        if pool_type == "max":
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg":
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg+max":
            x1 = F.avg_pool2d(x, kernel_size=pool_size)
            x2 = F.max_pool2d(x, kernel_size=pool_size)
            x = x1 + x2
        else:
            raise Exception("Incorrect argument!")

        return x


class ConvBlock5x5(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.init_weight()

    def init_weight(self) -> None:
        init_layer(self.conv1)
        init_bn(self.bn1)

    def forward(self, input: torch.Tensor, pool_size: Tuple[int, int] = (2, 2), pool_type: str = "avg") -> torch.Tensor:
        x = input
        x = F.relu_(self.bn1(self.conv1(x)))

        if pool_type == "max":
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg":
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg+max":
            x1 = F.avg_pool2d(x, kernel_size=pool_size)
            x2 = F.max_pool2d(x, kernel_size=pool_size)
            x = x1 + x2
        else:
            raise Exception("Incorrect argument!")

        return x


def do_mixup(x: torch.Tensor, mixup_lambda: torch.Tensor) -> torch.Tensor:
    """Mixup x of even indexes (0, 2, 4, ...) with x of odd indexes 
    (1, 3, 5, ...).

    Args:
      x: (batch_size * 2, ...)
      mixup_lambda: (batch_size * 2,)

    Returns:
      out: (batch_size, ...)
    """
    out = (x[0 :: 2].transpose(0, -1) * mixup_lambda[0 :: 2] + \
        x[1 :: 2].transpose(0, -1) * mixup_lambda[1 :: 2]).transpose(0, -1)
    return out


@dataclass(frozen=True)
class UnifiedCnnConfig:
    # Frontend
    sample_rate: int
    window_size: int
    hop_size: int
    mel_bins: int
    fmin: int
    fmax: int
    classes_num: int

    # Backbone
    conv_block_type: str  # 'convblock' (3x3x2) or 'convblock5x5' (5x5x1)
    channels: Tuple[int, ...]  # e.g., (64,128,256,512) or (64,...,2048)
    pool_sizes: Tuple[Tuple[int, int], ...]  # per stage, e.g., ((2,2),...,(1,1))

    # Augment / regularization
    create_spec_augmenter: bool  # must match original class for strict state_dict loading
    enable_specaug_in_forward: bool
    conv_dropout_p: float  # dropout after each conv stage


def _validate_cfg(cfg: UnifiedCnnConfig) -> None:
    if cfg.conv_block_type not in {"convblock", "convblock5x5"}:
        raise ValueError(f"Unsupported conv_block_type: {cfg.conv_block_type}")

    if len(cfg.channels) != len(cfg.pool_sizes):
        raise ValueError(
            f"channels length ({len(cfg.channels)}) must equal pool_sizes length ({len(cfg.pool_sizes)})"
        )

    if cfg.mel_bins != 64:
        # This repo's models hardcode bn0=BatchNorm2d(64), so mel_bins must be 64.
        raise ValueError("This equivalence test assumes mel_bins == 64 (to match bn0=BatchNorm2d(64) in models.py)")


class UnifiedCnn(nn.Module):
    """A unified configurable CNN that can reproduce Cnn6 / Cnn10 / Cnn14 and
    Cnn14_no_specaug / Cnn14_no_dropout exactly (with matching config).

    Important: module attribute names are kept identical to the original classes
    so that `load_state_dict(..., strict=True)` works.
    """

    def __init__(self, cfg: UnifiedCnnConfig):
        super().__init__()
        _validate_cfg(cfg)
        self.cfg = cfg

        from torchlibrosa.augmentation import SpecAugmentation  # pylint: disable=import-outside-toplevel
        from torchlibrosa.stft import LogmelFilterBank, Spectrogram  # pylint: disable=import-outside-toplevel

        window = "hann"
        center = True
        pad_mode = "reflect"
        ref = 1.0
        amin = 1e-10
        top_db = None

        # Must match original attribute names.
        self.spectrogram_extractor = Spectrogram(
            n_fft=cfg.window_size,
            hop_length=cfg.hop_size,
            win_length=cfg.window_size,
            window=window,
            center=center,
            pad_mode=pad_mode,
            freeze_parameters=True,
        )

        self.logmel_extractor = LogmelFilterBank(
            sr=cfg.sample_rate,
            n_fft=cfg.window_size,
            n_mels=cfg.mel_bins,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
            ref=ref,
            amin=amin,
            top_db=top_db,
            freeze_parameters=True,
        )

        if cfg.create_spec_augmenter:
            # Must match the original augmenter hyperparameters.
            self.spec_augmenter = SpecAugmentation(
                time_drop_width=64,
                time_stripes_num=2,
                freq_drop_width=8,
                freq_stripes_num=2,
            )

        self.bn0 = nn.BatchNorm2d(64)

        block_cls = ConvBlock if cfg.conv_block_type == "convblock" else ConvBlock5x5

        in_ch = 1
        for idx, out_ch in enumerate(cfg.channels, start=1):
            setattr(self, f"conv_block{idx}", block_cls(in_channels=in_ch, out_channels=out_ch))
            in_ch = out_ch

        last_ch = cfg.channels[-1]
        self.fc1 = nn.Linear(last_ch, last_ch, bias=True)
        self.fc_audioset = nn.Linear(last_ch, cfg.classes_num, bias=True)

    def forward(self, input: torch.Tensor, mixup_lambda: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        x = self.spectrogram_extractor(input)
        x = self.logmel_extractor(x)

        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training and self.cfg.enable_specaug_in_forward and hasattr(self, "spec_augmenter"):
            x = self.spec_augmenter(x)

        if self.training and mixup_lambda is not None:
            x = do_mixup(x, mixup_lambda)

        for idx, pool_size in enumerate(self.cfg.pool_sizes, start=1):
            conv_block = getattr(self, f"conv_block{idx}")
            x = conv_block(x, pool_size=pool_size, pool_type="avg")
            if self.cfg.conv_dropout_p and self.cfg.conv_dropout_p > 0:
                x = nn.functional.dropout(x, p=float(self.cfg.conv_dropout_p), training=self.training)

        x = torch.mean(x, dim=3)

        (x1, _) = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2

        x = nn.functional.dropout(x, p=0.5, training=self.training)
        x = nn.functional.relu_(self.fc1(x))
        embedding = nn.functional.dropout(x, p=0.5, training=self.training)
        clipwise_output = torch.sigmoid(self.fc_audioset(x))

        return {"clipwise_output": clipwise_output, "embedding": embedding}


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().detach().cpu().item())


def assert_output_equal(out_a: Dict[str, torch.Tensor], out_b: Dict[str, torch.Tensor], *, tag: str) -> None:
    if out_a.keys() != out_b.keys():
        raise AssertionError(f"{tag}: output keys mismatch: {out_a.keys()} vs {out_b.keys()}")

    for k in out_a.keys():
        ta = out_a[k]
        tb = out_b[k]
        if ta.shape != tb.shape:
            raise AssertionError(f"{tag}: {k} shape mismatch: {ta.shape} vs {tb.shape}")

        # Expect bitwise identical if graph and RNG are aligned.
        if not torch.equal(ta, tb):
            diff = _max_abs_diff(ta, tb)
            raise AssertionError(f"{tag}: {k} not exactly equal, max_abs_diff={diff}")


def assert_state_dict_keys_equal(model_a: nn.Module, model_b: nn.Module, *, tag: str) -> None:
    keys_a = set(model_a.state_dict().keys())
    keys_b = set(model_b.state_dict().keys())

    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    if only_a or only_b:
        msg = (
            f"{tag}: state_dict keys mismatch\n"
            f"Only in A ({len(only_a)}): {only_a[:20]}{' ...' if len(only_a) > 20 else ''}\n"
            f"Only in B ({len(only_b)}): {only_b[:20]}{' ...' if len(only_b) > 20 else ''}"
        )
        raise AssertionError(msg)


def build_cfg_for(model_name: str, *, sample_rate: int, window_size: int, hop_size: int, mel_bins: int, fmin: int, fmax: int,
                  classes_num: int) -> UnifiedCnnConfig:
    if model_name == "Cnn6":
        return UnifiedCnnConfig(
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num,
            conv_block_type="convblock5x5",
            channels=(64, 128, 256, 512),
            pool_sizes=((2, 2), (2, 2), (2, 2), (2, 2)),
            create_spec_augmenter=True,
            enable_specaug_in_forward=True,
            conv_dropout_p=0.2,
        )

    if model_name == "Cnn10":
        return UnifiedCnnConfig(
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num,
            conv_block_type="convblock",
            channels=(64, 128, 256, 512),
            pool_sizes=((2, 2), (2, 2), (2, 2), (2, 2)),
            create_spec_augmenter=True,
            enable_specaug_in_forward=True,
            conv_dropout_p=0.2,
        )

    if model_name == "Cnn14":
        return UnifiedCnnConfig(
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num,
            conv_block_type="convblock",
            channels=(64, 128, 256, 512, 1024, 2048),
            pool_sizes=((2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (1, 1)),
            create_spec_augmenter=True,
            enable_specaug_in_forward=True,
            conv_dropout_p=0.2,
        )

    if model_name == "Cnn14_no_specaug":
        return UnifiedCnnConfig(
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num,
            conv_block_type="convblock",
            channels=(64, 128, 256, 512, 1024, 2048),
            pool_sizes=((2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (1, 1)),
            create_spec_augmenter=False,  # must match original class
            enable_specaug_in_forward=False,
            conv_dropout_p=0.2,
        )

    if model_name == "Cnn14_no_dropout":
        return UnifiedCnnConfig(
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num,
            conv_block_type="convblock",
            channels=(64, 128, 256, 512, 1024, 2048),
            pool_sizes=((2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (1, 1)),
            create_spec_augmenter=True,
            enable_specaug_in_forward=True,
            conv_dropout_p=0.0,  # key difference
        )

    raise ValueError(f"Unknown model_name: {model_name}")


def instantiate_original(model_name: str, *, sample_rate: int, window_size: int, hop_size: int, mel_bins: int, fmin: int, fmax: int,
                         classes_num: int) -> nn.Module:
    try:
        from pytorch import models as original_models  # pylint: disable=import-outside-toplevel
    except Exception as e:
        raise RuntimeError(
            "instantiate_original() requires the original repo package layout (pytorch/models.py). "
            "UnifiedCnn itself is standalone, but this equivalence helper needs the repo."
        ) from e

    cls = getattr(original_models, model_name)
    return cls(sample_rate, window_size, hop_size, mel_bins, fmin, fmax, classes_num)


def run_one_case(model_name: str, *, device: torch.device, data_length: int, batch_size: int,
                 sample_rate: int, window_size: int, hop_size: int, mel_bins: int, fmin: int, fmax: int,
                 classes_num: int) -> None:
    original = instantiate_original(
        model_name,
        sample_rate=sample_rate,
        window_size=window_size,
        hop_size=hop_size,
        mel_bins=mel_bins,
        fmin=fmin,
        fmax=fmax,
        classes_num=classes_num,
    ).to(device)

    cfg = build_cfg_for(
        model_name,
        sample_rate=sample_rate,
        window_size=window_size,
        hop_size=hop_size,
        mel_bins=mel_bins,
        fmin=fmin,
        fmax=fmax,
        classes_num=classes_num,
    )
    unified = UnifiedCnn(cfg).to(device)

    # Structural compatibility check: if the merged model is truly equivalent, its
    # state_dict keys should match exactly.
    assert_state_dict_keys_equal(original, unified, tag=f"{model_name}/state_dict_keys")

    # Save random weights from original, then load into unified strictly.
    state = copy.deepcopy(original.state_dict())
    unified.load_state_dict(state, strict=True)

    x = torch.randn(batch_size, data_length, device=device)

    # 1) eval() mode: no randomness from dropout/specaug, should match.
    original.eval()
    unified.eval()
    with torch.no_grad():
        out_a = original(x)
        out_b = unified(x)
    assert_output_equal(out_a, out_b, tag=f"{model_name}/eval")

    # 2) train() mode: align RNG before each forward so dropout/specaug are identical.
    original.train()
    unified.train()

    torch.manual_seed(1234)
    out_a = original(x)

    torch.manual_seed(1234)
    out_b = unified(x)

    assert_output_equal(out_a, out_b, tag=f"{model_name}/train")


def main() -> int:
    device = torch.device("cpu")

    # Keep these consistent with the repo's assumptions (bn0 expects mel_bins=64).
    sample_rate = 32000
    window_size = 1024
    hop_size = 320
    mel_bins = 64
    fmin = 50
    fmax = 14000
    classes_num = 10

    # data_length only needs to be long enough for STFT frames to exist.
    batch_size = 2
    data_length = 32000

    cases: List[str] = [
        "Cnn6",
        "Cnn10",
        "Cnn14",
        "Cnn14_no_specaug",
        "Cnn14_no_dropout",
    ]

    for name in cases:
        run_one_case(
            name,
            device=device,
            data_length=data_length,
            batch_size=batch_size,
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num,
        )
        print(f"PASS: {name}", flush=True)

    print("ALL PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
