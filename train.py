import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.io as io
from dotenv import load_dotenv
from PIL import Image
from pytorch_msssim import ms_ssim
from torch.nn.parameter import Parameter
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from torchvision.utils import make_grid
from tqdm import tqdm

import wandb


class KodakDataset(Dataset):
    def __init__(self, root_directory, transform=None):
        super().__init__()

        self.root_directory = Path(root_directory)
        self.transform = transform
        self.image_paths = sorted(self.root_directory.glob("kodim*.png"))

        if not self.image_paths:
            raise FileNotFoundError(
                f"No kodim*.png files found in {self.root_directory}"
            )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, subscript):
        image_path = self.image_paths[subscript]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, image_path.name


class ImageNet(Dataset):
    def __init__(self, cache_file, root_directory, transform=None):
        super().__init__()

        self.root_directory = Path(root_directory)

        with open(cache_file, "r") as f:
            self.image_paths = sorted(json.load(f))

        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, subscript):
        image_path = self.image_paths[subscript]
        image = io.read_image(
            self.root_directory / image_path, mode=io.ImageReadMode.RGB
        )

        if self.transform:
            image = self.transform(image)

        return image, image_path


def add_quantization_noise(tensor):
    noise = (torch.rand_like(tensor) - 0.5) / 255.0
    tensor += noise
    return tensor.clamp(min=0.0, max=1.0)


class GDN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.in_channels = in_channels
        self.beta_prime = Parameter(torch.ones(in_channels), requires_grad=True)
        self.gamma_prime = Parameter(
            torch.eye(in_channels) * (2**-5 + 1e-4) ** 0.5,
            requires_grad=True,
        )

    def forward(self, x):
        beta = torch.clamp(self.beta_prime, min=2**-5) ** 2 - 2**-10
        gamma = (
            torch.clamp(((self.gamma_prime + self.gamma_prime.mT) / 2) ** 2, min=2**-5)
            - 2**-10
        )
        return x / torch.sqrt(
            torch.conv2d(x**2, gamma.view(*gamma.shape, 1, 1), bias=beta)
        )


class IGDN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.in_channels = in_channels
        self.beta_prime = Parameter(torch.ones(in_channels), requires_grad=True)
        self.gamma_prime = Parameter(
            torch.eye(in_channels) * (2**-5 + 1e-4) ** 0.5,
            requires_grad=True,
        )

    def forward(self, x):
        beta = torch.clamp(self.beta_prime, min=2**-5) ** 2 - 2**-10
        gamma = (
            torch.clamp(((self.gamma_prime + self.gamma_prime.mT) / 2) ** 2, min=2**-5)
            - 2**-10
        )
        return x * torch.sqrt(
            torch.conv2d(x**2, gamma.view(*gamma.shape, 1, 1), bias=beta)
        )


class NonParametricDensity(nn.Module):
    def __init__(self, grid_size, sampling_points, in_channels):
        super().__init__()

        self.in_channels = in_channels
        self.register_buffer("grid_start", torch.tensor(-float(grid_size)))
        self.register_buffer("grid_end", torch.tensor(float(grid_size)))
        self.register_buffer("grid_step", torch.tensor(1.0 / sampling_points))

        initial_points = int((self.grid_end - self.grid_start) / self.grid_step) + 1

        self.heights = Parameter(
            torch.full((in_channels, initial_points), 1.0 / initial_points),
            requires_grad=True,
        )

    @property
    def grid_points(self):
        return self.heights.shape[1]

    def _interpolate(self, values):
        values = values.clamp(min=self.grid_start, max=self.grid_end)

        index = (
            ((values - self.grid_start) / self.grid_step)
            .long()
            .clamp(min=0, max=(self.grid_points - 2))
        )

        left_value = self.grid_start + index * self.grid_step
        t = (values - left_value) / self.grid_step

        left_height = torch.gather(self.heights, dim=1, index=index)
        right_height = torch.gather(self.heights, dim=1, index=(index + 1))

        return (1 - t) * left_height + t * right_height

    def loss(self, y):
        _, C, _, _ = y.shape
        y = y.permute(1, 0, 2, 3).reshape(C, -1)
        density = self._interpolate(y)
        return -torch.log(density + 1e-9).mean()

    @torch.no_grad()
    def normalize(self):
        self.heights.clamp_(min=0.0)
        trapezoid_area = (
            0.5 * (self.heights[:, :-1] + self.heights[:, 1:]) * self.grid_step
        )
        self.heights.data /= trapezoid_area.sum(dim=1, keepdim=True)

    @torch.no_grad()
    def expand(self, y: torch.Tensor):
        _, C, _, _ = y.shape
        y = y.permute(1, 0, 2, 3).reshape(C, -1)

        y_min = y.min()
        y_max = y.max()
        expanded = False

        if y_min < self.grid_start.item():
            n = int((self.grid_start - y_min) / self.grid_step) + 1
            self.grid_start -= n * self.grid_step

            edge_height = self.heights[:, :1].detach().clone()
            heights_extension = edge_height.expand(-1, n).clone()
            heights_extension = torch.full(
                (self.in_channels, n),
                self.heights[:, 0].mean().item(),
                device=self.heights.device,
            )
            self.heights = Parameter(
                torch.cat([heights_extension, self.heights], dim=1),
                requires_grad=True,
            )
            expanded = True

        if y_max > self.grid_end.item():
            n = int((y_max - self.grid_end) / self.grid_step) + 1
            self.grid_end += n * self.grid_step

            heights_extension = torch.full(
                (self.in_channels, n),
                self.heights[:, -1].mean().item(),
                device=self.heights.device,
            )
            self.heights = Parameter(
                torch.cat([self.heights, heights_extension], dim=1),
                requires_grad=True,
            )
            expanded = True

        if expanded:
            self.normalize()

        return expanded

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        heights = state_dict.get(prefix + "heights")
        if heights is not None:
            self.register_parameter(
                "heights", Parameter(torch.empty_like(heights), requires_grad=True)
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


def _make_dct_matrix(N, device=None, dtype=torch.float32)
    n = torch.arange(N, device=device, dtype=dtype)
    k = torch.arange(N, device=device, dtype=dtype)
    D = torch.cos(math.pi / N * (n[None, :] + 0.5) * k[:, None])  # D[k, n]
    D[0] *= 1.0 / math.sqrt(N)
    D[1:] *= math.sqrt(2.0 / N)
    return D


def _dct2(x, D):
    return torch.einsum("kH,lW,...HW->...kl", D, D, x)


def _idct2(X, D):
    return torch.einsum("kH,lW,...kl->...HW", D, D, X)


class DCTConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        bias=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.weight_dct = Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        if bias:
            self.bias = Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        D = _make_dct_matrix(kernel_size)
        self.register_buffer("_D", D)

        self._init_weights()

    def _init_weights(self):
        w_spatial = torch.empty_like(self.weight_dct)
        nn.init.kaiming_uniform_(w_spatial, a=math.sqrt(5))
        with torch.no_grad():
            self.weight_dct.copy_(_dct2(w_spatial, self._D))

        if self.bias is not None:
            fan_in = self.in_channels * self.kernel_size**2
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def weight(self):
        return _idct2(self.weight_dct, self._D)

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)

    @torch.no_grad()
    def normalize_(self):
        w = self.weight
        norm = w.norm(p=2, dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
        self.weight_dct.copy_(_dct2(w / norm, self._D))


class DCTConvTranspose2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        bias=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

        self.weight_dct = Parameter(
            torch.empty(in_channels, out_channels, kernel_size, kernel_size)
        )
        if bias:
            self.bias = Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        D = _make_dct_matrix(kernel_size)
        self.register_buffer("_D", D)

        self._init_weights()

    def _init_weights(self):
        w_spatial = torch.empty_like(self.weight_dct)
        nn.init.kaiming_uniform_(w_spatial, a=math.sqrt(5))
        with torch.no_grad():
            self.weight_dct.copy_(_dct2(w_spatial, self._D))

        if self.bias is not None:
            fan_in = self.out_channels * self.kernel_size**2
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def weight(self) -> torch.Tensor:
        return _idct2(self.weight_dct, self._D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose2d(
            x, self.weight, self.bias, self.stride, self.padding, self.output_padding
        )

    @torch.no_grad()
    def normalize_(self):
        w = self.weight
        norm = w.norm(p=2, dim=(0, 2, 3), keepdim=True).clamp(min=1e-8)
        self.weight_dct.copy_(_dct2(w / norm, self._D))


class AnalysisTransform(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = DCTConv2d(
            in_channels, out_channels, kernel_size=9, stride=4, padding=4
        )
        self.gdn1 = GDN(in_channels=out_channels)
        self.conv2 = DCTConv2d(
            out_channels, out_channels, kernel_size=5, stride=2, padding=2
        )
        self.gdn2 = GDN(in_channels=out_channels)
        self.conv3 = DCTConv2d(
            out_channels, out_channels, kernel_size=5, stride=2, padding=2
        )
        self.gdn3 = GDN(in_channels=out_channels)

    def forward(self, x):
        x = self.gdn1(self.conv1(x))
        x = self.gdn2(self.conv2(x))
        x = self.gdn3(self.conv3(x))
        return x


class SynthesisTransform(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.igdn1 = IGDN(in_channels)
        self.conv1 = DCTConvTranspose2d(
            in_channels,
            in_channels,
            kernel_size=5,
            stride=2,
            padding=2,
            output_padding=1,
        )
        self.igdn2 = IGDN(in_channels)
        self.conv2 = DCTConvTranspose2d(
            in_channels,
            in_channels,
            kernel_size=5,
            stride=2,
            padding=2,
            output_padding=1,
        )
        self.igdn3 = IGDN(in_channels)
        self.conv3 = DCTConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=9,
            stride=4,
            padding=4,
            output_padding=3,
        )

    def forward(self, x):
        x = self.conv1(self.igdn1(x))
        x = self.conv2(self.igdn2(x))
        x = self.conv3(self.igdn3(x))
        return x


class EndToEndCompressionModel(nn.Module):
    def __init__(self, in_channels, filter_count, multiplier):
        super().__init__()

        self.multiplier = multiplier
        self.analysis = AnalysisTransform(in_channels, filter_count)
        self.synthesis = SynthesisTransform(filter_count, in_channels)
        self.density_model = NonParametricDensity(
            grid_size=4.0, sampling_points=20, in_channels=filter_count
        )

    def forward(self, x):
        y = self.analysis(x)

        if self.training:
            noise = torch.rand_like(y) - 0.5
            y_tilde = y + noise
        else:
            y_tilde = torch.round(y)

        x_hat = self.synthesis(y_tilde)

        B, _, H, W = x.size()
        distortion = F.mse_loss(x_hat, x, reduction="mean")
        nll_loss = self.density_model.loss(y_tilde)
        latent_elements = y_tilde.numel() / B
        rate = (nll_loss / math.log(2)) * (latent_elements / (H * W))
        loss = rate + self.multiplier * distortion

        return {
            "loss": loss,
            "x_hat": x_hat,
            "y_tilde": y_tilde,
            "rate": rate,
            "distortion": distortion,
        }


@torch.no_grad()
def normalize_filters(model: EndToEndCompressionModel):
    for module in model.analysis.modules():
        if isinstance(module, DCTConv2d):
            module.normalize_()

    for module in model.synthesis.modules():
        if isinstance(module, DCTConvTranspose2d):
            module.normalize_()


@torch.no_grad()
def evaluate_kodak(model, device):
    model.eval()

    dataset = KodakDataset(
        root_directory=os.environ["KODAK_DATASET_DIRECTORY"],
        transform=v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        ),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    total_psnr = 0.0
    total_bpp = 0.0
    total_mse = 0.0
    total_msssim = 0.0
    images = []

    for i, (x, name) in enumerate(loader):
        x = x.to(device)
        _, _, H, W = x.shape

        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        x_padded = F.pad(x, (0, pad_w, 0, pad_h))

        outputs = model(x_padded)

        x_hat = outputs["x_hat"].clamp(0, 1)[:, :, :H, :W]
        x_orig = x[:, :, :H, :W]

        mse = torch.mean((x_hat - x_orig) ** 2).item()
        psnr = -10 * math.log10(mse) if mse > 0 else float("inf")
        msssim = ms_ssim(x_orig, x_hat, data_range=1.0).item()

        y_tilde = outputs["y_tilde"]
        nll = model.density_model.loss(y_tilde).item()
        bpp = (nll / math.log(2)) * (y_tilde.numel() / (H * W))

        total_psnr += psnr
        total_bpp += bpp
        total_mse += mse
        total_msssim += msssim

        if i < 4:
            image = make_grid(torch.cat([x_orig, x_hat], dim=0), nrow=2)
            images.append(
                wandb.Image(
                    image,
                    caption=f"{name[0]}, PSNR: {psnr:.2f} dB, bpp: {bpp:.4f}, MS-SSIM: {msssim:.4f}",
                )
            )

    n = len(dataset)
    metrics = {
        "eval/mean_psnr": total_psnr / n,
        "eval/mean_bpp": total_bpp / n,
        "eval/mean_mse": total_mse / n,
        "eval/mean_msssim": total_msssim / n,
        "eval/reconstructions": images,
    }

    model.train()

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--multiplier", type=float, default=1000.0)
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    load_dotenv()

    wandb.init(
        project="bls2017",
        config={
            "multiplier": args.multiplier,
            "lr": args.lr or 1e-4,
            "batch_size": 32,
            "filter_count": 192,
        },
        resume="allow",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = EndToEndCompressionModel(
        in_channels=3, filter_count=192, multiplier=args.multiplier
    ).to(device)

    dataset = ImageNet(
        os.environ["VALID_IMAGENET_PATHS_PATH"],
        os.environ["IMAGENET_256_DATASET_DIRECTORY"],
        transform=v2.Compose(
            [
                v2.ToDtype(torch.float32, scale=True),
                add_quantization_noise,
            ]
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=3,
        pin_memory=True,
        prefetch_factor=2,
    )

    main_model_parameters = []
    density_model_parameters = []

    for name, parameter in model.named_parameters():
        if "density_model" in name:
            density_model_parameters.append(parameter)
        else:
            main_model_parameters.append(parameter)

    main_model_optimizer = optim.Adam(main_model_parameters, lr=(args.lr or 1e-4))
    density_model_optimizer = optim.SGD(density_model_parameters, lr=1e-2)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        main_model_optimizer, mode="min", factor=0.1, patience=10, min_lr=1e-7
    )

    epochs = 250
    epoch = 0
    epoch_steps = 0

    if (checkpoint_path := args.checkpoint) and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["main_model_state_dict"])
        main_model_optimizer.load_state_dict(
            checkpoint["main_model_optimizer_state_dict"]
        )
        density_model_optimizer.load_state_dict(
            checkpoint["density_model_optimizer_state_dict"]
        )

        if args.lr is not None:
            for param_group in main_model_optimizer.param_groups:
                param_group["lr"] = args.lr

        epoch = args.epoch if args.epoch is not None else checkpoint["epochs"]
        model.multiplier = args.multiplier
        print(f"Resumed at epoch {epoch + 1}")

    def save_checkpoint(root_directory):
        save_path = os.path.join(root_directory, f"checkpoint_{int(time.time())}.pt")
        torch.save(
            {
                "main_model_state_dict": model.state_dict(),
                "main_model_optimizer_state_dict": main_model_optimizer.state_dict(),
                "density_model_optimizer_state_dict": density_model_optimizer.state_dict(),
                "epochs": epoch,
            },
            save_path,
        )

    try:
        while epoch < epochs:
            model.train()
            epoch_loss = 0.0
            epoch_rate = 0.0
            epoch_distortion = 0.0

            pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}")

            for images, _ in pbar:
                images = images.to(device)

                main_model_optimizer.zero_grad()
                density_model_optimizer.zero_grad()

                outputs = model(images)
                loss = outputs["loss"]

                loss.backward()

                torch.nn.utils.clip_grad_norm_(density_model_parameters, max_norm=1.0)

                main_model_optimizer.step()
                density_model_optimizer.step()

                model.density_model.normalize()
                normalize_filters(model)

                if epoch_steps > 0 and epoch_steps % 100 == 0:
                    expanded = model.density_model.expand(outputs["y_tilde"])
                    if expanded:
                        density_model_parameters = list(
                            model.density_model.parameters()
                        )
                        density_model_optimizer = optim.SGD(
                            density_model_parameters, lr=1e-2
                        )

                epoch_steps += 1
                epoch_loss += loss.item()
                epoch_rate += outputs["rate"].item()
                epoch_distortion += outputs["distortion"].item()

                lr = main_model_optimizer.param_groups[0]["lr"]

                wandb.log(
                    {
                        "train/loss": loss.item(),
                        "train/rate": outputs["rate"].item(),
                        "train/distortion": outputs["distortion"].item(),
                        "train/lr": lr,
                        "step": epoch_steps,
                    }
                )

                pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "rate": f"{outputs['rate'].item():.4f}",
                        "distortion": f"{outputs['distortion'].item():.4f}",
                        "lr": f"{lr:.2e}",
                    }
                )

            n_batches = len(loader)
            avg_epoch_loss = epoch_loss / n_batches
            avg_epoch_rate = epoch_rate / n_batches
            avg_epoch_distortion = epoch_distortion / n_batches

            scheduler.step(avg_epoch_loss)

            eval_metrics = evaluate_kodak(model, device)

            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train/epoch_loss": avg_epoch_loss,
                    "train/epoch_rate": avg_epoch_rate,
                    "train/epoch_distortion": avg_epoch_distortion,
                    **eval_metrics,
                }
            )

            print(
                f"epoch {epoch + 1} — loss: {avg_epoch_loss:.4f}  "
                f"rate: {avg_epoch_rate:.4f}  distortion: {avg_epoch_distortion:.6f}  "
                f"PSNR: {eval_metrics['eval/mean_psnr']:.2f} dB  "
                f"bpp: {eval_metrics['eval/mean_bpp']:.4f}  "
                f"MS-SSIM: {eval_metrics['eval/mean_msssim']:.4f}"
            )

            epoch += 1

            print("Saving checkpoint...")
            save_checkpoint("checkpoints")
    except KeyboardInterrupt:
        pass
    finally:
        print("Saving checkpoint...")
        save_checkpoint("checkpoints")
        wandb.finish()
