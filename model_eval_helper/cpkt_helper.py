'''
Helper methods for loading and saving cpkt's!
'''

import os, torch, time

CKPT_DIR = "checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

def save_checkpoint(path, policy, optimizer, epoch, train_loss, val_loss,
                    extra=None, history=None, run_info=None, scheduler=None):
    torch.save({
        "epoch": epoch,                          # last completed epoch index
        "epochs_trained": epoch + 1,             # total count, even across resumes
        "model_state": policy.state_dict(),
        "optim_state": optimizer.state_dict(),
        "sched_state": scheduler.state_dict() if scheduler else None,
        "train_loss": float(train_loss),         # plain float, even if a GPU tensor is passed
        "val_loss": float(val_loss),
        "history": history or {},                # per-epoch loss curves
        "run_info": run_info or {},              # episodes, hyperparameters, etc.
        "extra": extra or {},                    # model config (chunk_sz, hidden_dim, scale)
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": str(torch.__version__), # plain string (TorchVersion breaks weights_only loading)
        "rng_state": torch.get_rng_state(),      # CPU RNG, so resumed runs are reproducible
    }, path)

def load_checkpoint(path, policy, optimizer=None, device="cuda"):
    # weights_only=False because these are your own files and hold more than plain tensors
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optim_state"])
    return ckpt["epoch"] + 1, ckpt   # next epoch to run