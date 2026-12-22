import torch
import json
from torch import nn

def format_number(num):
    if num >= 10**12:
        return str(round(num/10**12, 2))+"T"
    elif num >= 10**9:
        return str(round(num/10**9, 2))+"B"
    elif num >= 10**6:
        return str(round(num/10**6, 2))+"M"
    elif num >= 10**3:
        return str(round(num/10**3, 2))+"k"
    else:
        return str(round(num, 5))

def model_summary(model: nn.Module, show_parameters: bool=False):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = f"""\n***MODEL SUMMARY***\nTotal Parameters: {format_number(total_params)}\nTrainable Parameters: {format_number(trainable_params)}\n"""
    if show_parameters:
        summary += "Parameter Summary:\n"
        for name, param in model.named_parameters():
            summary += f"{name}: {param.numel():,}\n"
    return summary

def make_lr_scheduler(optimizer: torch.optim.Optimizer, num_steps: int, warmup: float, decay: float, final: float, peak_lr: float, start_step: int=-1):
    assert warmup > 0 and warmup <= 1, "warmup must be proportion between 0 and 1"
    assert decay > 0 and decay <= 1, "decay must be proportion between 0 and 1"
    assert final > 0 and final <= 1, "final must be proportion between 0 and 1"
    warmup_steps = int(num_steps*warmup)
    decay_steps = int(num_steps*decay)
    stable_steps = num_steps-warmup_steps-decay_steps

    def lr_lambda(step: int):
        if step < warmup_steps:
            return step/warmup_steps
        elif step < warmup_steps + stable_steps:
            return 1.0
        else:
            return (1-final)*(1-(step-warmup_steps-stable_steps)/decay_steps)+final
    if start_step != -1:
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", peak_lr)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch=start_step)

class ModelCheckpoint:
    def __init__(self, config: dict, model_path: str, optim_path: str, wandb_id: str):
        self.config = config
        self.tokens_seen = 0
        self.total_steps = 0
        self.current_epoch = 0
        self.train_loss = None
        self.validation_loss = None
        self.train_ppl = None
        self.validation_ppl = None
        self.best_validation_loss = float("inf")
        self.model_path = model_path
        self.optim_path = optim_path
        self.wandb_id = wandb_id

    def from_file(path: str):
        with open(path, "rb") as f:
            json_data = json.load(f)
        new = ModelCheckpoint(json_data["config"], model_path=json_data["model_path"], optim_path=json_data["optim_path"])
        new.tokens_seen = json_data["tokens_seen"]
        new.total_steps = json_data["total_steps"]
        new.current_epoch = json_data["current_epoch"]
        new.train_loss = json_data["train_loss"]
        new.train_ppl = json_data["train_ppl"]
        new.validation_loss = json_data["validation_loss"]
        new.validation_ppl = json_data["validation_ppl"]
        new.best_validation_loss = json_data["best_validation_loss"]
        new.wandb_id = json_data["wandb_id"]
        return new
    
    def save(self, path: str):
        json_data = {
                        "config": self.config,
                        "tokens_seen": self.tokens_seen,
                        "total_steps": self.total_steps,
                        "current_epoch": self.current_epoch,
                        "train_loss": self.train_loss,
                        "train_ppl": self.train_ppl,
                        "validation_loss": self.validation_loss,
                        "validation_ppl": self.validation_ppl,
                        "best_validation_loss": self.best_validation_loss,
                        "model_path": self.model_path,
                        "optim_path":self.optim_path,
                        "wandb_id": self.wandb_id
                    }
        with open(path, "w") as f:
            json.dump(json_data, f)