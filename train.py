import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import (
    ReduceLROnPlateau,
    StepLR,
    MultiStepLR,
    ExponentialLR,
    CosineAnnealingLR
)
from transformers import set_seed
from accelerate import Accelerator
import matplotlib.pyplot as plt
from tqdm import tqdm

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from model import config         
from model import Tacotron2
from data import TTSDataSet, TTSCollator, BatchSampler, denormalize, Tokenizer

# ============================================
# CONFIGURATION - Hardcoded values
# ============================================

# Setup Config
EXPERIMENT_NAME = "tacotron2_experiment"
RUN_NAME = "run_001"
WORKING_DIRECTORY = "./checkpoints"
SAVE_AUDIO_GEN = "./generated_plots"
PATH_TO_TRAIN_MANIFEST = r"C:\Users\Zeeshan\Desktop\Tacotron-TTS\data\csv\train.csv"
PATH_TO_VAL_MANIFEST = r"C:\Users\Zeeshan\Desktop\Tacotron-TTS\data\csv\test.csv"
RESUME_FROM_CHECKPOINT = None  # e.g., "checkpoint_50"
SEED = 42

# Training Config
TRAINING_EPOCHS = 500
CONSOLE_OUT_ITERS = 5
WANDB_LOG_ITERS = 5
CHECKPOINT_EPOCHS = 25
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-6
ADAM_EPS = 1e-6

# Learning Rate Scheduler Config
USE_SCHEDULER = True
SCHEDULER_TYPE = "ReduceLROnPlateau"
STEP_SIZE = 100
GAMMA = 0.1
MILESTONES = [100, 200, 300]
PATIENCE = 10
FACTOR = 0.5
T_MAX = 50
ETA_MIN = 1e-6

# Model Config
CHARACTER_EMBED_DIM = 512
ENCODER_KERNEL_SIZE = 5
ENCODER_N_CONVOLUTIONS = 3
ENCODER_EMBED_DIM = 512
ENCODER_DROPOUT_P = 0.5
DECODER_RNN_EMBED_DIM = 1024
DECODER_DROPOUT_P = 0.1
DECODER_PRENET_DIM = 256
DECODER_PRENET_DEPTH = 2
DECODER_PRENET_DROPOUT_P = 0.5
DECODER_POSTNET_NUM_CONVS = 5
DECODER_POSTNET_N_FILTERS = 512
DECODER_POSTNET_KERNEL_SIZE = 5
DECODER_POSTNET_DROPOUT_P = 0.5
ATTENTION_DIM = 128
ATTENTION_DROPOUT_P = 0.1
ATTENTION_LOCATION_N_FILTERS = 32
ATTENTION_LOCATION_KERNEL_SIZE = 31

# Dataset Config
SAMPLING_RATE = 22050
NUM_MELS = 80
N_FFT = 1024
WINDOW_SIZE = 1024
HOP_SIZE = 256
MIN_DB = -100.0
MAX_SCALED_ABS = 1.0
FMIN = 0
FMAX = 8000
NUM_WORKERS = 4
LOG_WANDB = False

# ============================================
# MAIN TRAINING FUNCTION
# ============================================

def main():
    if SEED is not None:
        set_seed(SEED)

    path_to_experiment = os.path.join(WORKING_DIRECTORY, EXPERIMENT_NAME)
    accelerator = Accelerator(
        project_dir=path_to_experiment,
        log_with="wandb" if LOG_WANDB else None
    )

    accelerator.print(f"Device: {accelerator.device}")
    accelerator.print(f"Number of processes: {accelerator.num_processes}")

    if LOG_WANDB:
        accelerator.init_trackers(
            project_name=EXPERIMENT_NAME, 
            init_kwargs={"wandb": {"name": RUN_NAME}}
        )

    # Create directories
    if accelerator.is_main_process:
        os.makedirs(SAVE_AUDIO_GEN, exist_ok=True)
        os.makedirs(path_to_experiment, exist_ok=True)

    # ============================================
    # MODEL
    # ============================================

    tokenizer = Tokenizer()
    model = Tacotron2(config)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accelerator.print(f"Total Trainable Parameters: {total_params:,}")

    # ============================================
    # OPTIMIZER
    # ============================================

    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=WEIGHT_DECAY, 
        eps=ADAM_EPS
    )

    # ============================================
    # DATASET
    # ============================================

    collator = TTSCollator()

    trainset = TTSDataSet(
        PATH_TO_TRAIN_MANIFEST, 
        sample_rate=SAMPLING_RATE, 
        n_fft=N_FFT, 
        window_size=WINDOW_SIZE, 
        hop_size=HOP_SIZE, 
        f_min=FMIN, 
        f_max=FMAX, 
        n_mels=NUM_MELS, 
        min_db=MIN_DB, 
        max_abs_val=MAX_SCALED_ABS
    )

    testset = TTSDataSet(
        PATH_TO_VAL_MANIFEST, 
        sample_rate=SAMPLING_RATE, 
        n_fft=N_FFT, 
        window_size=WINDOW_SIZE, 
        hop_size=HOP_SIZE, 
        f_min=FMIN, 
        f_max=FMAX, 
        n_mels=NUM_MELS, 
        min_db=MIN_DB, 
        max_abs_val=MAX_SCALED_ABS
    )

    train_sampler = BatchSampler(
        trainset, 
        batch_size=BATCH_SIZE, 
        drop_last=accelerator.num_processes > 1
    )

    trainloader = DataLoader(
        trainset, 
        batch_sampler=train_sampler, 
        num_workers=NUM_WORKERS,
        collate_fn=collator,
        pin_memory=True
    )

    testloader = DataLoader(
        testset, 
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS,
        collate_fn=collator,
        pin_memory=True
    )

    # ============================================
    # PREPARE FOR DISTRIBUTED TRAINING
    # ============================================

    model, optimizer, trainloader, testloader = accelerator.prepare(
        model, optimizer, trainloader, testloader
    )

    # ============================================
    # LEARNING RATE SCHEDULER
    # ============================================

    scheduler = None
    if USE_SCHEDULER:
        accelerator.print(f"Using {SCHEDULER_TYPE} scheduler")
        
        if SCHEDULER_TYPE == "StepLR":
            scheduler = StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)
        elif SCHEDULER_TYPE == "MultiStepLR":
            scheduler = MultiStepLR(optimizer, milestones=MILESTONES, gamma=GAMMA)
        elif SCHEDULER_TYPE == "ExponentialLR":
            scheduler = ExponentialLR(optimizer, gamma=GAMMA)
        elif SCHEDULER_TYPE == "CosineAnnealingLR":
            scheduler = CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=ETA_MIN)
        elif SCHEDULER_TYPE == "ReduceLROnPlateau":
            scheduler = ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=FACTOR, 
                patience=PATIENCE,
                min_lr=1e-6
            )
        else:
            raise ValueError(f"Unknown scheduler type: {SCHEDULER_TYPE}")

    # ============================================
    # LOAD CHECKPOINT (if resuming)
    # ============================================

    if RESUME_FROM_CHECKPOINT is not None:
        path_to_checkpoint = os.path.join(path_to_experiment, RESUME_FROM_CHECKPOINT)
        
        with accelerator.main_process_first():
            accelerator.load_state(path_to_checkpoint)
        
        completed_epochs = int(RESUME_FROM_CHECKPOINT.split("_")[-1]) + 1
        completed_steps = completed_epochs * len(trainloader)
        accelerator.print(f"Resuming from Epoch: {completed_epochs}")

        if scheduler is not None:
            scheduler_path = os.path.join(path_to_checkpoint, "scheduler.pth")
            if os.path.exists(scheduler_path):
                scheduler.load_state_dict(torch.load(scheduler_path))
                accelerator.print("Scheduler state restored")
    else:
        completed_epochs = 0
        completed_steps = 0

    # ============================================
    # TRAINING LOOP WITH PROGRESS BARS
    # ============================================

    for epoch in range(completed_epochs, TRAINING_EPOCHS):
        accelerator.print(f"\n{'='*50}")
        accelerator.print(f"Epoch: {epoch+1}/{TRAINING_EPOCHS}")
        accelerator.print(f"{'='*50}")
        
        # === TRAINING WITH PROGRESS BAR ===
        model.train()
        epoch_loss = 0.0
        
        train_pbar = tqdm(
            trainloader,
            desc=f"Training Epoch {epoch+1}",
            leave=False,
            disable=not accelerator.is_main_process,
            ncols=100,
            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
        
        for texts, text_lens, mels, stops, encoder_mask, decoder_mask in train_pbar:
            mels_out, mels_postnet_out, stop_preds, _ = model(
                texts, text_lens, mels, encoder_mask, decoder_mask
            )

            # Compute losses
            mel_loss = F.mse_loss(mels_out, mels)
            refined_mel_loss = F.mse_loss(mels_postnet_out, mels)
            stop_loss = F.binary_cross_entropy_with_logits(
                stop_preds.reshape(-1, 1), 
                stops.reshape(-1, 1)
            )
            loss = mel_loss + refined_mel_loss + stop_loss

            # Backward pass
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

            # Logging
            loss = torch.mean(accelerator.gather_for_metrics(loss)).item()
            mel_loss = torch.mean(accelerator.gather_for_metrics(mel_loss)).item()
            refined_mel_loss = torch.mean(accelerator.gather_for_metrics(refined_mel_loss)).item()
            stop_loss = torch.mean(accelerator.gather_for_metrics(stop_loss)).item()
            
            epoch_loss += loss

            train_pbar.set_postfix({
                'Loss': f'{loss:.4f}',
                'Mel': f'{mel_loss:.4f}',
                'RMel': f'{refined_mel_loss:.4f}',
                'Stop': f'{stop_loss:.4f}'
            })

            if completed_steps % CONSOLE_OUT_ITERS == 0:
                accelerator.print(
                    f"Step {completed_steps}/{TRAINING_EPOCHS * len(trainloader)} | "
                    f"Loss: {loss:.4f} | Mel: {mel_loss:.4f} | RMel: {refined_mel_loss:.4f} | Stop: {stop_loss:.4f}"
                )
           
            if LOG_WANDB and completed_steps % WANDB_LOG_ITERS == 0:
                accelerator.log({
                    "train_loss": loss,
                    "mel_loss": mel_loss, 
                    "refined_mel_loss": refined_mel_loss, 
                    "stop_loss": stop_loss,
                }, step=completed_steps)
         
            completed_steps += 1

        train_pbar.close()
        accelerator.wait_for_everyone()
        
        avg_train_loss = epoch_loss / len(trainloader)
        accelerator.print(f"Average Training Loss: {avg_train_loss:.4f}")

        # === VALIDATION WITH PROGRESS BAR ===
        model.eval()
        accelerator.print("-- VALIDATION --")
        
        val_mel_loss, val_rmel_loss, val_stop_loss, num_losses = 0, 0, 0, 0
        save_first = True
        
        val_pbar = tqdm(
            testloader,
            desc="Validation",
            leave=False,
            disable=not accelerator.is_main_process,
            ncols=80
        )
        
        for texts, text_lens, mels, stops, encoder_mask, decoder_mask in val_pbar:
            with torch.no_grad():
                mels_out, mels_postnet_out, stop_preds, attention_weights = model(
                    texts, text_lens, mels, encoder_mask, decoder_mask
                )

            mel_loss = F.mse_loss(mels_out, mels)
            refined_mel_loss = F.mse_loss(mels_postnet_out, mels)
            stop_loss = F.binary_cross_entropy_with_logits(
                stop_preds.reshape(-1, 1), 
                stops.reshape(-1, 1)
            )

            val_mel_loss += mel_loss
            val_rmel_loss += refined_mel_loss
            val_stop_loss += stop_loss
            num_losses += 1

            val_pbar.set_postfix({
                'Mel': f'{mel_loss.item():.4f}',
                'RMel': f'{refined_mel_loss.item():.4f}'
            })

            # Save visualization for first batch
            if accelerator.is_main_process and save_first:
                true_mel = denormalize(mels[0].T.cpu())
                pred_mel = denormalize(mels_postnet_out[0].T.cpu())
                attention = attention_weights[0].T.cpu()

                fig, axes = plt.subplots(3, 1, figsize=(8, 12))
                
                axes[0].imshow(true_mel, aspect='auto', origin='lower')
                axes[0].set_title("True Mel")
                axes[0].set_ylabel("Mel bins")
                
                axes[1].imshow(pred_mel, aspect='auto', origin='lower')
                axes[1].set_title("Predicted Mel")
                axes[1].set_ylabel("Mel bins")
                
                axes[2].imshow(attention, aspect='auto', origin='lower')
                axes[2].set_title("Attention Alignment")
                axes[2].set_ylabel("Character Index")
                axes[2].set_xlabel("Decoder Steps")
                
                plt.tight_layout()
                plt.savefig(os.path.join(SAVE_AUDIO_GEN, f"epoch_{epoch}_result.png"))
                plt.close()
                save_first = False

        val_pbar.close()

        # Average validation losses
        val_mel_loss = torch.mean(accelerator.gather_for_metrics(val_mel_loss)).item() / num_losses
        val_rmel_loss = torch.mean(accelerator.gather_for_metrics(val_rmel_loss)).item() / num_losses
        val_stop_loss = torch.mean(accelerator.gather_for_metrics(val_stop_loss)).item() / num_losses
        val_loss = val_mel_loss + val_rmel_loss + val_stop_loss
        
        accelerator.print(
            f"Val Loss: {val_loss:.4f} | Mel: {val_mel_loss:.4f} | RMel: {val_rmel_loss:.4f} | Stop: {val_stop_loss:.4f}"
        )
        
        if LOG_WANDB:
            accelerator.log({
                "val_loss": val_loss,
                "val_mel_loss": val_mel_loss, 
                "val_refined_mel_loss": val_rmel_loss, 
                "val_stop_loss": val_stop_loss,
            }, step=completed_steps)
        
        # === UPDATE LEARNING RATE ===
        if scheduler is not None:
            if SCHEDULER_TYPE == "ReduceLROnPlateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
            
            current_lr = optimizer.param_groups[0]['lr']
            accelerator.print(f"Learning Rate: {current_lr:.2e}")
            
            if LOG_WANDB:
                accelerator.log({"learning_rate": current_lr}, step=completed_steps)
        
        # === SAVE CHECKPOINT ===
        if epoch % CHECKPOINT_EPOCHS == 0:
            accelerator.print("Saving Checkpoint!")
            path_to_checkpoint = os.path.join(path_to_experiment, f"checkpoint_{epoch}")
            accelerator.save_state(output_dir=path_to_checkpoint, safe_serialization=False)
            
            if scheduler is not None:
                scheduler_path = os.path.join(path_to_checkpoint, "scheduler.pth")
                torch.save(scheduler.state_dict(), scheduler_path)
        
        completed_epochs += 1

    # Save final model
    accelerator.print("\nSaving Final Model!")
    final_checkpoint_path = os.path.join(path_to_experiment, "final_checkpoint")
    accelerator.save_state(output_dir=final_checkpoint_path, safe_serialization=False)

    if scheduler is not None:
        scheduler_path = os.path.join(final_checkpoint_path, "scheduler.pth")
        torch.save(scheduler.state_dict(), scheduler_path)

    accelerator.end_training()
    print("Training complete!")

if __name__ == "__main__":
    main()