"""
Standalone script to train a U-Net based detector model.

This script handles the entire training pipeline, including on-the-fly data
generation, model and loss function definitions, a two-stage training loop,
and a final evaluation that generates performance reports and diagnostic plots.
"""

import argparse
import copy
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import blimpy as bl
import matplotlib.pyplot as plt
import numpy as np
import setigen as stg
import torch
import torch._dynamo
from astropy import units as u
from torch import nn, optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ==============================================================================
#  1. CONFIGURATION
# ==============================================================================

# Signal generation parameters
SIGNAL_SNR_RANGE = (1.5, 10)
SIGNAL_DEFINITIONS = {
    'drifting_narrowband': {
        'generator': 'add_constant_signal',
        'params': {
            'width_df_multiplier': lambda: np.random.uniform(1, 10),
            'f_profile_type': 'gaussian',
            'drift_rate': lambda: np.random.uniform(-0.5, 0.5) * u.Hz / u.s
        }
    },
    'frb_pulse': {
        'generator': 'add_signal',
        'params': {
            'f_width_percent': 0.4,
            'duration': lambda frame: frame.dt * np.random.randint(2, 5)
        }
    },
    'blob': {
        'generator': 'add_signal',
        'params': {
            'f_width_percent': lambda: np.random.uniform(0.1, 0.25),
            'duration': lambda frame: frame.dt * np.random.randint(int(frame.tchans * 0.1), int(frame.tchans * 0.3))
        }
    }
}
ALLOWED_SIGNALS = list(SIGNAL_DEFINITIONS.keys())

# Model and data resolution configurations
CONFIGS = {
    'high_freq': {'frame_shape': (16, 1024), 'allowed_signals': ALLOWED_SIGNALS},
    'high_time': {'frame_shape': (512, 128), 'allowed_signals': ALLOWED_SIGNALS},
    'mid_res':   {'frame_shape': (256, 256), 'allowed_signals': ALLOWED_SIGNALS}
}

# Paths to background noise data from filterbank files
FILTERBANK_PATHS = {
    'high_freq': '/datax2/projects/LOFTS/2024-10-09/B1508+55/B1508+55.rawspec.0000.fil',
    'high_time': '/datax2/projects/LOFTS/2024-10-09/B1508+55/B1508+55.rawspec.0001.fil',
    'mid_res':   '/datax2/projects/LOFTS/2024-10-09/B1508+55/B1508+55.rawspec.0002.fil'
}

# ==============================================================================
#  2. HELPER FUNCTIONS
# ==============================================================================

def format_time(seconds: float) -> str:
    """Formats a duration in seconds into a human-readable string (h/m/s)."""
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes > 0:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"

def setup_logger(log_file_path: Path) -> logging.Logger:
    """Configures a logger to write to both a file and stdout."""
    logger = logging.getLogger(str(log_file_path))
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    file_handler = logging.FileHandler(log_file_path, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger

def preprocess_np(arr: np.ndarray) -> np.ndarray:
    """Normalizes a numpy array by subtracting the median and scaling by the standard deviation."""
    arr = arr.astype(np.float32)
    if arr.std() == 0:
        return arr
    arr = arr - np.median(arr, axis=1, keepdims=True)
    return arr / (arr.std() + 1e-6)

def add_astrosignal(frame: stg.Frame, mode: str, **kwargs) -> dict:
    """Injects a synthetic astrophysical signal into a setigen frame."""
    config = CONFIGS[mode]
    noise_mean, noise_std = frame.get_noise_stats()
    if noise_std == 0:
        noise_std = 1.0

    signal_level = noise_mean + noise_std * np.random.uniform(*SIGNAL_SNR_RANGE)
    signal_type = kwargs.get('signal_type', np.random.choice(config['allowed_signals']))
    signal_def = SIGNAL_DEFINITIONS[signal_type]

    f_start = kwargs.get('f_start', frame.get_frequency(np.random.randint(int(0.2 * frame.fchans), int(0.8 * frame.fchans))))

    if signal_def['generator'] == 'add_constant_signal':
        params = signal_def['params']
        drift_rate = kwargs.get('drift_rate', params['drift_rate']())
        width_mult = params['width_df_multiplier']
        width_hz = frame.df * (width_mult() if callable(width_mult) else width_mult)

        frame.add_constant_signal(
            f_start=f_start,
            drift_rate=drift_rate,
            level=signal_level,
            width=width_hz,
            f_profile_type=params['f_profile_type']
        )
        return {'signal_type': signal_type, 'f_start': f_start, 'drift_rate': drift_rate}

    elif signal_def['generator'] == 'add_signal':
        params = signal_def['params']
        get_duration = params['duration']
        duration_s = kwargs.get('duration', get_duration(frame))

        max_t_start = max(0, frame.tchans * frame.dt - duration_s)
        t_start_s = kwargs.get('t_start', np.random.uniform(0, max_t_start))

        f_width_percent_val = params['f_width_percent']
        f_width_percent = f_width_percent_val() if callable(f_width_percent_val) else f_width_percent_val
        f_width_hz = frame.df * frame.fchans * f_width_percent

        # Custom time profile for boxcar signal
        t_profile = lambda t: np.where((t >= t_start_s) & (t < t_start_s + duration_s), signal_level, 0)

        frame.add_signal(
            stg.constant_path(f_start=f_start, drift_rate=0 * u.Hz / u.s),
            t_profile,
            stg.gaussian_f_profile(width=f_width_hz)
        )
        return {'signal_type': signal_type, 'f_start': f_start, 'duration': duration_s, 't_start': t_start_s}

def get_real_slice(full_data: np.ndarray, tile_shape: tuple) -> np.ndarray | None:
    """Extracts a random 2D slice from a larger data array."""
    if full_data.shape[0] < tile_shape[0] or full_data.shape[1] < tile_shape[1]:
        return None
    max_t_start = full_data.shape[0] - tile_shape[0]
    max_f_start = full_data.shape[1] - tile_shape[1]
    t_start = np.random.randint(0, max_t_start + 1)
    f_start = np.random.randint(0, max_f_start + 1)
    return full_data[t_start: t_start + tile_shape[0], f_start: f_start + tile_shape[1]]

def generate_pair(mode: str, case: str, real_data: np.ndarray, header: dict, difficulty: str) -> tuple:
    """Generates a pair of spectrograms and a corresponding label for training."""
    tile_shape = CONFIGS[mode]['frame_shape']
    df, dt = abs(header['foff']) * 1e6, header['tsamp']
    fch1, ascending = header['fch1'], header['foff'] > 0

    slice1 = get_real_slice(real_data, tile_shape)
    slice2 = get_real_slice(real_data, tile_shape) if difficulty == 'realistic' else copy.deepcopy(slice1)

    if slice1 is None or slice2 is None:
        return None, None, 0

    frame1 = stg.Frame.from_data(df=df, dt=dt, fch1=fch1, ascending=ascending, data=slice1)
    frame2 = stg.Frame.from_data(df=df, dt=dt, fch1=fch1, ascending=ascending, data=slice2)

    if case == 'astro_match':
        params = add_astrosignal(frame1, mode)
        add_astrosignal(frame2, mode, **params)
        label = 1
    elif case == 'astro_mismatch':
        if np.random.rand() > 0.5:
            add_astrosignal(frame1, mode)  # Signal vs. No-Signal
        else:
            add_astrosignal(frame1, mode)  # Signal A vs. Signal B
            add_astrosignal(frame2, mode)
        label = 0
    elif case == 'rfi_only_mismatch':
        label = 0  # Two different real RFI backgrounds
    elif case == 'empty_sky_match':
        label = 1 if difficulty == 'simplified' else 0
    else:
        raise ValueError(f"Unknown case: {case}")

    return frame1, frame2, label

# ==============================================================================
#  3. MODEL AND DATASET CLASSES
# ==============================================================================

def GN(channels: int, groups: int = 8) -> nn.Module:
    """Group Normalization layer, ensuring groups are not more than channels."""
    return nn.GroupNorm(min(groups, channels), channels)

class UNet(nn.Module):
    """
    A U-Net architecture for image reconstruction combined with a projection
    head for contrastive learning.
    """
    def __init__(self, in_channels: int = 1, out_channels: int = 1, latent_dim: int = 512):
        super().__init__()
        self.enc1 = self._conv_block(in_channels, 32)
        self.enc2 = self._conv_block(32, 64)
        self.enc3 = self._conv_block(64, 128)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = self._conv_block(128, 128)

        self.up3   = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.dec3  = self._conv_block(256, 128)
        self.up2   = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2  = self._conv_block(128, 64)
        self.up1   = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1  = self._conv_block(64, 32)

        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

        self.projection_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, latent_dim),
        )

    @staticmethod
    def _conv_block(ch_in: int, ch_out: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, padding=1),
            GN(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))
        z = self.projection_head(b)
        z_normalized = F.normalize(z, p=2, dim=1)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        recon = torch.sigmoid(self.out_conv(d1))
        return recon, z_normalized

class CombinedLoss(nn.Module):
    """
    A combined loss function that includes a weighted reconstruction loss
    (MSE) and a contrastive loss.
    """
    def __init__(self, alpha: float, margin: float, weight_factor: int, percentile: float = 99.5):
        super().__init__()
        self.alpha = alpha
        self.margin = margin
        self.weight_factor = weight_factor
        self.percentile = percentile

    def _weighted_mse(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculates MSE with higher weight on bright pixels (signals)."""
        B, C, _, _ = target.shape
        threshold = torch.quantile(target.view(B, C, -1), self.percentile / 100.0, dim=2, keepdim=True).view(B, C, 1, 1)
        weights = 1.0 + (self.weight_factor - 1.0) * (target > threshold).float()
        return (weights * (output - target).pow(2)).mean()

    def _contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Calculates contrastive loss based on pairwise distance."""
        distance = F.pairwise_distance(z1, z2)
        loss_positive = y * distance.pow(2)
        loss_negative = (1 - y) * F.relu(self.margin - distance).pow(2)
        return (loss_positive + loss_negative).mean()

    def forward(self, rec1, img1, rec2, img2, z1, z2, y) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recon_loss = self._weighted_mse(rec1, img1) + self._weighted_mse(rec2, img2)
        contrastive_loss = self._contrastive_loss(z1, z2, y)
        total_loss = recon_loss + self.alpha * contrastive_loss
        return total_loss, recon_loss, contrastive_loss

class SpectrogramPairDataset(Dataset):
    """A PyTorch dataset that generates pairs of spectrograms on the fly."""
    def __init__(self, num_samples: int, mode: str, filterbank_path: str, difficulty: str):
        self.num_samples = num_samples
        self.mode = mode
        self.difficulty = difficulty

        if self.difficulty == 'simplified':
            self.case_probs = {'astro_match': 0.45, 'astro_mismatch': 0.45, 'empty_sky_match': 0.1}
        else:
            self.case_probs = {'astro_match': 0.4, 'astro_mismatch': 0.4, 'rfi_only_mismatch': 0.2}
        self.cases = list(self.case_probs.keys())
        self.probs = list(self.case_probs.values())

        print(f"INFO: Loading real background data for '{self.mode}' from {filterbank_path}...")
        wf = bl.Waterfall(str(filterbank_path))
        self.header = wf.header
        self.real_data = wf.data[:, 0, :] if wf.data.ndim == 3 else wf.data
        print("INFO: Data loaded successfully.")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple:
        case = np.random.choice(self.cases, p=self.probs)
        frame1, frame2, label_val = generate_pair(self.mode, case, self.real_data, self.header, self.difficulty)

        img1 = torch.from_numpy(preprocess_np(frame1.get_data())[None, ...])
        img2 = torch.from_numpy(preprocess_np(frame2.get_data())[None, ...])
        label = torch.tensor(label_val, dtype=torch.float32)

        return img1, img2, label

# ==============================================================================
#  4. TRAINING AND EVALUATION LOOPS
# ==============================================================================

def train_epoch(model, dataloader, optimizer, loss_fn, scaler, device, logger, epoch, total_epochs, freeze_head=False):
    """Runs a single training epoch."""
    model.train()
    if freeze_head:
        for param in model.projection_head.parameters():
            param.requires_grad = False

    running_loss = {"total": 0., "recon": 0., "contrast": 0.}
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)

    for imgs1, imgs2, labels in pbar:
        imgs = torch.cat([imgs1, imgs2]).to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            recs, z_vecs = model(imgs)
            rec1, rec2 = recs.chunk(2)
            z1, z2 = z_vecs.chunk(2)
            total, recon, contrast = loss_fn(rec1, imgs1.to(device), rec2, imgs2.to(device), z1, z2, labels)

        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss["total"] += total.item()
        running_loss["recon"] += recon.item()
        running_loss["contrast"] += contrast.item()
        pbar.set_postfix(loss=total.item())

    if freeze_head:
        for param in model.projection_head.parameters():
            param.requires_grad = True

    n = len(dataloader)
    avg_total = running_loss["total"] / n
    avg_recon = running_loss["recon"] / n
    avg_contrast = running_loss["contrast"] / n

    logger.info(f"Epoch {epoch}: Total={avg_total:.4f} | Recon={avg_recon:.4f} | Contrast={avg_contrast:.4f}")
    return avg_total, avg_recon, avg_contrast

def collect_distances(model, dataloader, device, n_samples):
    """Collects latent space distances for evaluation."""
    model.eval()
    match_distances, mismatch_distances = [], []
    count = 0
    with torch.no_grad():
        for img1, img2, label in tqdm(dataloader, desc="Collecting distances", total=min(len(dataloader), n_samples // dataloader.batch_size)):
            _, z1 = model(img1.to(device))
            _, z2 = model(img2.to(device))
            d = F.pairwise_distance(z1, z2)

            for i in range(label.shape[0]):
                if label[i].item() == 1:
                    match_distances.append(d[i].item())
                else:
                    mismatch_distances.append(d[i].item())
                count += 1
                if count >= n_samples:
                    return np.array(match_distances), np.array(mismatch_distances)

    return np.array(match_distances), np.array(mismatch_distances)

# ==============================================================================
#  5. MAIN EXECUTION
# ==============================================================================

def main(args):
    overall_start_time = time.time()

    # Training Hyperparameters
    SAMPLES_PER_EPOCH = 1024
    BATCH_SIZE = 32
    EPOCHS_STAGE1, LR_STAGE1 = 30, 5e-4
    EPOCHS_STAGE2, LR_STAGE2 = 35, 1e-4
    WARMUP_EPOCHS = 5
    EVAL_SAMPLES = 20000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = min(os.cpu_count(), 20)

    print("=" * 70)
    print(f"Starting training run at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Using device: {device} with {num_workers} workers.")
    print(f"Mode to run: {args.mode or 'all'}")
    print("=" * 70)

    # --- Automatic Run ID Generation ---
    if args.run_id:
        session_id = args.run_id
    else:
        hyperparam_str = f"A{int(args.alpha*100)}_M{int(args.margin*100)}_W{args.weight_factor}"
        training_runs_dir = Path("training_runs")
        training_runs_dir.mkdir(exist_ok=True)
        run_numbers = [int(re.match(r'run_(\d+)', d.name).group(1)) for d in training_runs_dir.iterdir() if d.is_dir() and re.match(r'run_(\d+)', d.name)]
        next_run_number = max(run_numbers) + 1 if run_numbers else 1
        session_id = f"run_{next_run_number}_{hyperparam_str}"
    print(f"INFO: Run ID set to: {session_id}")

    modes_to_run = [args.mode] if args.mode else CONFIGS.keys()

    for mode in modes_to_run:
        mode_start_time = time.time()
        print(f"\n{'='*25} STARTING MODE: {mode.upper()} {'='*25}")

        fb_path = Path(FILTERBANK_PATHS.get(mode, ''))
        if not fb_path.exists():
            print(f"WARNING: Filterbank for '{mode}' not found at {fb_path}. Skipping.")
            continue

        run_dir = Path("training_runs") / f"{session_id}_{mode}"
        plot_dir = run_dir / "plots"
        run_dir.mkdir(parents=True, exist_ok=True)
        plot_dir.mkdir(exist_ok=True)

        logger = setup_logger(run_dir / "training_log.log")
        logger.info(f"Using real background from: {fb_path}")

        model = UNet().to(device)
        if torch.__version__.startswith('2.'):
            try:
                model = torch.compile(model)
                logger.info("PyTorch 2.0+ detected. Model compiled successfully.")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}. Falling back to eager mode.")

        loss_fn = CombinedLoss(alpha=args.alpha, margin=args.margin, weight_factor=args.weight_factor)
        scaler = GradScaler()
        all_losses = {"total": [], "recon": [], "contrast": []}

        # --- Stage 1: Simplified Backgrounds ---
        stage1_start_time = time.time()
        logger.info("--- Starting Stage 1: Simplified Backgrounds ---")
        dataset1 = SpectrogramPairDataset(SAMPLES_PER_EPOCH, mode, fb_path, "simplified")
        dl1 = DataLoader(dataset1, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0))
        optimizer = optim.Adam(model.parameters(), lr=LR_STAGE1)
        for ep in range(1, EPOCHS_STAGE1 + 1):
            avg_tot, avg_rec, avg_con = train_epoch(model, dl1, optimizer, loss_fn, scaler, device, logger, ep, EPOCHS_STAGE1)
            all_losses["total"].append(avg_tot)
            all_losses["recon"].append(avg_rec)
            all_losses["contrast"].append(avg_con)
        logger.info(f"--- Stage 1 complete. Time: {format_time(time.time() - stage1_start_time)} ---")

        # --- Stage 2: Realistic Backgrounds ---
        stage2_start_time = time.time()
        logger.info("--- Starting Stage 2: Realistic Backgrounds ---")
        dataset2 = SpectrogramPairDataset(SAMPLES_PER_EPOCH, mode, fb_path, "realistic")
        dl2 = DataLoader(dataset2, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0))
        optimizer = optim.Adam(model.parameters(), lr=LR_STAGE2)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
        for ep in range(1, EPOCHS_STAGE2 + 1):
            logger.info(f"Starting Stage 2 Epoch {ep}/{EPOCHS_STAGE2} with LR={scheduler.get_last_lr()[0]:.2e}")
            avg_tot, avg_rec, avg_con = train_epoch(model, dl2, optimizer, loss_fn, scaler, device, logger, ep + EPOCHS_STAGE1, EPOCHS_STAGE1 + EPOCHS_STAGE2, freeze_head=(ep <= WARMUP_EPOCHS))
            all_losses["total"].append(avg_tot)
            all_losses["recon"].append(avg_rec)
            all_losses["contrast"].append(avg_con)
            scheduler.step()
        logger.info(f"--- Stage 2 complete. Time: {format_time(time.time() - stage2_start_time)} ---")

        final_model_path = run_dir / f"model_{mode}.pth"
        state_dict_to_save = model._orig_mod.state_dict() if hasattr(model, '_orig_mod') else model.state_dict()
        torch.save(state_dict_to_save, final_model_path)
        logger.info(f"Model for mode '{mode}' saved to {final_model_path}")

        # --- Final Evaluation and Reporting ---
        logger.info("--- Starting Final Evaluation ---")
        plt.style.use("dark_background")

        fig_loss, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        ax1.plot(all_losses["total"], label="Total")
        ax1.plot(all_losses["recon"], label="Recon", ls="--")
        ax1.set_title(f"Training Loss ({mode.upper()})"); ax1.legend(); ax1.grid(alpha=0.3)
        ax1.axvline(x=EPOCHS_STAGE1 - 0.5, color="yellow", ls=":", label="Stage 2 Start")
        ax2.plot(all_losses["contrast"], label="Contrastive", color="lime", ls=":")
        ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(alpha=0.3)
        ax2.axvline(x=EPOCHS_STAGE1 - 0.5, color="yellow", ls=":")
        plt.tight_layout()
        fig_loss.savefig(plot_dir / "loss_curves.png", dpi=120)
        plt.close(fig_loss)

        eval_dataloader = DataLoader(dataset2, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=True)
        match_d, mismatch_d = collect_distances(model, eval_dataloader, device, n_samples=EVAL_SAMPLES)

        fig_hist, ax_hist = plt.subplots(figsize=(10, 6))
        ax_hist.hist(mismatch_d, bins=50, alpha=0.7, label="Mismatch", density=True)
        ax_hist.hist(match_d, bins=50, alpha=0.7, label="Match", density=True)
        ax_hist.axvline(x=args.margin, color='red', ls='--', label=f'Margin ({args.margin})')
        ax_hist.set_title(f"Latent Distance Distribution ({mode.upper()})")
        ax_hist.set_xlabel("Euclidean Distance"); ax_hist.legend(); ax_hist.grid(alpha=0.3)
        plt.tight_layout()
        fig_hist.savefig(plot_dir / "distance_histogram.png", dpi=120)
        plt.close(fig_hist)

        report_path = run_dir / "report.txt"
        with report_path.open("w") as f:
            f.write(f"=== Model Training Report: {mode.upper()} ===\n")
            f.write(f"Run ID: {session_id}\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Background File: {fb_path.name}\n\n")
            f.write("--- Hyperparameters ---\n")
            f.write(f"Contrastive Alpha: {args.alpha}\n")
            f.write(f"Contrastive Margin: {args.margin}\n")
            f.write(f"Reconstruction Weight Factor: {args.weight_factor}\n\n")
            f.write("--- Evaluation Metrics ---\n")
            separation_gap = mismatch_d.mean() - match_d.mean()
            f.write(f"Match distances    : μ={match_d.mean():.4f}, σ={match_d.std():.4f}\n")
            f.write(f"Mismatch distances : μ={mismatch_d.mean():.4f}, σ={mismatch_d.std():.4f}\n")
            f.write(f"Separation Gap     : {separation_gap:.4f}\n")

        logger.info(f"Detailed report written to {report_path}")
        logger.info(f"\n{'='*25} FINISHED MODE: {mode.upper()} | TOTAL TIME: {format_time(time.time() - mode_start_time)} {'='*25}")

    print("\n" + "=" * 70)
    print("All specified models have been trained.")
    print(f"Total script execution time: {format_time(time.time() - overall_start_time)}")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a multi-resolution detector model.")
    parser.add_argument("--mode", type=str, choices=CONFIGS.keys(), default=None, help="Specify a single mode to train. If not provided, all modes will be trained.")
    parser.add_argument("--run_id", type=str, default=None, help="Specify a custom run ID to override automatic naming.")
    parser.add_argument('--alpha', type=float, default=0.1, help="Weight of the contrastive loss.")
    parser.add_argument('--margin', type=float, default=0.8, help="Margin for the contrastive loss.")
    parser.add_argument('--weight_factor', type=int, default=100, help="Weighting for signal pixels in reconstruction loss.")
    args = parser.parse_args()
    main(args)