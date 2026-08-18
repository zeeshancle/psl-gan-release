import os, cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
import torch
import config

def evaluate_model(gen, val_loader):
    """Compute average SSIM and PSNR on validation set."""
    gen.eval()
    total_ssim, total_psnr, num_samples = 0.0, 0.0, 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)
            y_fake = gen(x)

            # Unnormalize
            y_fake = y_fake * 0.5 + 0.5
            y = y * 0.5 + 0.5

            y_fake_np = (y_fake.squeeze().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            y_np = (y.squeeze().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

            if y_np.ndim == 3 and y_np.shape[2] == 3:
                y_fake_np = cv2.cvtColor(y_fake_np, cv2.COLOR_RGB2GRAY)
                y_np = cv2.cvtColor(y_np, cv2.COLOR_RGB2GRAY)

            total_ssim += ssim(y_np, y_fake_np, data_range=255)
            total_psnr += psnr(y_np, y_fake_np, data_range=255)
            num_samples += 1

    gen.train()
    return total_ssim / num_samples, total_psnr / num_samples


def plot_losses(loss_history, epoch, folder="loss_plots"):
    """Plot and save training losses."""
    os.makedirs(folder, exist_ok=True)
    x_range = list(range(1, epoch+1))

    plt.figure(figsize=(12, 7))
    for key, values in loss_history.items():
        plt.plot(x_range, values[:epoch], label=key, marker="o")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curves (Epochs 1 to {epoch})")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(folder, f"loss_0_{epoch}.png"))
    plt.close()
