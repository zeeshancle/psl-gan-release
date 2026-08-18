import torch
from utils import save_checkpoint, load_checkpoint, save_some_examples
import torch.nn as nn
import torch.optim as optim
import config
from dataset import MapDataset
from generator_model import Generator
from discriminator_model import Discriminator
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import csv
from datetime import datetime
import numpy as np
torch.backends.cudnn.benchmark = True
from evaluation import evaluate_model, plot_losses

torch.cuda.empty_cache()

# === LSGAN losses ===
def d_loss_lsgan(D_real, D_fake):
    loss_real = torch.mean((D_real - 1) ** 2)
    loss_fake = torch.mean(D_fake ** 2)
    return 0.5 * (loss_real + loss_fake)


def g_loss_lsgan(D_fake):
    return torch.mean((D_fake - 1) ** 2)


def train_fn(
    disc, gen, loader, opt_disc, opt_gen, l1_loss,
    g_scaler, d_scaler, loss_history, epoch, csv_path
):
    loop = tqdm(loader, leave=True)

    # Batch-wise storage
    epoch_D_loss, epoch_D_real, epoch_D_fake = [], [], []
    epoch_G_GAN, epoch_G_L1, epoch_G_total = [], [], []

    for idx, (x, y) in enumerate(loop):
        x = x.to(config.DEVICE)
        y = y.to(config.DEVICE)

        # === Train Discriminator ===
        with torch.cuda.amp.autocast():
            y_fake = gen(x)
            D_real = disc(x, y)
            D_fake = disc(x, y_fake.detach())

            D_loss = d_loss_lsgan(D_real, D_fake)

        disc.zero_grad()
        d_scaler.scale(D_loss).backward()
        #  Gradient clipping for D
        d_scaler.unscale_(opt_disc)
        torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=1.0)
        d_scaler.step(opt_disc)
        d_scaler.update()

        # === Train Generator (twice per D step) ===
        for _ in range(2):
            with torch.cuda.amp.autocast():
                y_fake = gen(x)
                D_fake = disc(x, y_fake)
                G_fake_loss = g_loss_lsgan(D_fake)
                L1 = l1_loss(y_fake, y) * config.L1_LAMBDA
                G_loss = G_fake_loss + L1

            opt_gen.zero_grad()
            g_scaler.scale(G_loss).backward()
            # Gradient clipping for G
            g_scaler.unscale_(opt_gen)
            torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
            g_scaler.step(opt_gen)
            g_scaler.update()

        # Collect batch losses
        epoch_D_loss.append(D_loss.item())
        epoch_D_real.append(D_real.mean().item())
        epoch_D_fake.append(D_fake.mean().item())
        epoch_G_GAN.append(G_fake_loss.item())
        epoch_G_L1.append(L1.item())
        epoch_G_total.append(G_loss.item())

        loop.set_postfix(
            D_real=epoch_D_real[-1],
            D_fake=epoch_D_fake[-1],
            G_GAN_Loss=epoch_G_GAN[-1],
            G_L1_Loss=epoch_G_L1[-1],
            G_Total_Loss=epoch_G_total[-1],
            D_Total_Loss=epoch_D_loss[-1]
        )

        if idx == 0 and epoch % 1 == 0:
            print("x range", x.min().item(), x.max().item(),
                  "y range", y.min().item(), y.max().item())
            print("x shape", x.shape, "y shape", y.shape)

    # === Store epoch averages ===
    d_loss = np.mean(epoch_D_loss)
    d_real = np.mean(epoch_D_real)
    d_fake = np.mean(epoch_D_fake)
    g_gan = np.mean(epoch_G_GAN)
    g_l1 = np.mean(epoch_G_L1)
    g_total = np.mean(epoch_G_total)

    loss_history["D_Total_Loss"].append(d_loss)
    loss_history["D_real"].append(d_real)
    loss_history["D_fake"].append(d_fake)
    loss_history["G_GAN_Loss"].append(g_gan)
    loss_history["G_L1_Loss"].append(g_l1)
    loss_history["G_Total_Loss"].append(g_total)

    with torch.no_grad():
        y_fake_dbg = gen(x[:1])
        D_real_dbg = disc(x[:1], y[:1])
        D_fake_dbg = disc(x[:1], y_fake_dbg)
    print(f"[Epoch {epoch + 1}] D_real mean: {D_real_dbg.mean().item():.4f}, "
          f"D_fake mean: {D_fake_dbg.mean().item():.4f}")

    # === Append to CSV ===
    with open(csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch + 1, d_loss, d_fake, d_real, g_gan, g_l1, g_total])


def main():
    start_time = datetime.now()

    disc = Discriminator(in_channels=3).to(config.DEVICE)
    gen = Generator(in_channels=3, features=64).to(config.DEVICE)
    opt_disc = optim.Adam(disc.parameters(), lr=config.LR_DISC, betas=(0.5, 0.999))
    opt_gen = optim.Adam(gen.parameters(), lr=config.LR_GEN, betas=(0.5, 0.999))

    L1_LOSS = nn.L1Loss()

    start_epoch = 0
    if getattr(config, "LOAD_MODEL", False):
        if os.path.exists(config.CHECKPOINT_GEN) and os.path.exists(config.CHECKPOINT_DISC):
            print("Loading checkpoints to resume training...")
            load_checkpoint(config.CHECKPOINT_GEN, gen, opt_gen, config.LR_GEN)
            load_checkpoint(config.CHECKPOINT_DISC, disc, opt_disc, config.LR_DISC)
            try:
                start_epoch = torch.load(config.CHECKPOINT_GEN, map_location=config.DEVICE)["epoch"]
                print(f" Resuming from epoch {start_epoch+1}...")
            except:
                print(" No epoch info found in checkpoint, starting fresh counters.")
        else:
            print(" No saved checkpoints found, starting training from scratch.")

    # === Data ===
    train_image_paths = [
        os.path.join(config.TRAIN_DIR, f)
        for f in sorted(os.listdir(config.TRAIN_DIR))
        if f.endswith(".png")
    ]

    val_image_paths = [
        os.path.join(config.VAL_DIR, f)
        for f in sorted(os.listdir(config.VAL_DIR))
        if f.endswith(".png")
    ]

    train_loader = DataLoader(
        MapDataset(image_files=train_image_paths),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS
    )

    val_loader = DataLoader(
        MapDataset(image_files=val_image_paths),
        batch_size=1,
        shuffle=False
    )


    g_scaler, d_scaler = torch.cuda.amp.GradScaler(), torch.cuda.amp.GradScaler()

    loss_history = {"D_Total_Loss": [], "D_real": [], "D_fake": [],
                    "G_GAN_Loss": [], "G_L1_Loss": [], "G_Total_Loss": []}
    os.makedirs("loss_logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("evaluation", exist_ok=True)

    csv_path = os.path.join("loss_logs", "loss_history.csv")
    if start_epoch == 0:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Epoch", "D_Total_Loss", "D_fake", "D_real",
                             "G_GAN_Loss", "G_L1_Loss", "G_Total_Loss", "Val_SSIM", "Val_PSNR"])

    best_metric = -float("inf")
    best_gen_path, best_disc_path = None, None

    for epoch in range(config.NUM_EPOCHS):
        print(f"\n Global Epoch [{epoch+1}/{config.NUM_EPOCHS}] | Total Batches: {len(train_loader)}")

        train_fn(disc, gen, train_loader, opt_disc, opt_gen, L1_LOSS,
                 g_scaler, d_scaler, loss_history, epoch, csv_path)

        avg_ssim, avg_psnr = evaluate_model(gen, val_loader)
        print(f"Validation -> SSIM: {avg_ssim:.4f}, PSNR: {avg_psnr:.2f} dB")

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch+1,
                loss_history["D_Total_Loss"][-1],
                loss_history["D_fake"][-1],
                loss_history["D_real"][-1],
                loss_history["G_GAN_Loss"][-1],
                loss_history["G_L1_Loss"][-1],
                loss_history["G_Total_Loss"][-1],
                avg_ssim, avg_psnr
            ])

        if config.SAVE_MODEL and (epoch + 1) % 5 == 0:
            save_checkpoint(gen, opt_gen, filename=config.CHECKPOINT_GEN)
            save_checkpoint(disc, opt_disc, filename=config.CHECKPOINT_DISC)

        combined_metric = avg_ssim + (avg_psnr / 100.0)
        if combined_metric > best_metric:
            best_metric = combined_metric
            if best_gen_path and os.path.exists(best_gen_path): os.remove(best_gen_path)
            if best_disc_path and os.path.exists(best_disc_path): os.remove(best_disc_path)
            best_gen_path = f"checkpoints/best_model_ep_{epoch+1}.gen.pth.tar"
            best_disc_path = f"checkpoints/best_model_ep_{epoch+1}.disc.pth.tar"
            save_checkpoint(gen, opt_gen, filename=best_gen_path)
            save_checkpoint(disc, opt_disc, filename=best_disc_path)
            print(f" New best model saved (epoch {epoch+1}) | SSIM={avg_ssim:.4f}, PSNR={avg_psnr:.2f}")

        save_some_examples(gen, val_loader, epoch, folder="evaluation")
        if (epoch + 1) % 10 == 0:
            plot_losses(loss_history, epoch+1)

    end_time = datetime.now()
    with open(os.path.join("loss_logs", "training_time.txt"), "w") as f:
        f.write(f"Training Start Time: {start_time}\n")
        f.write(f"Training End Time:   {end_time}\n")
        f.write(f"Total Training Time: {end_time - start_time}\n")

    print(f"\n Training completed in {end_time - start_time}")
    if best_gen_path: print(f" Best generator: {best_gen_path}")
    if best_disc_path: print(f" Best discriminator: {best_disc_path}")


if __name__ == "__main__":
    main()
