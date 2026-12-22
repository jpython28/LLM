import torch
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

def make_lr_scheduler(optimizer: torch.optim.Optimizer, num_steps: int, warmup: float, decay: float, final: float):
    assert warmup > 0 and warmup <= 1, "warmup must be proportion between 0 and 1"
    assert decay > 0 and decay <= 1, "decay must be proportion between 0 and 1"
    assert final > 0 and final <= 1, "final must be proportion between 0 and 1"
    warmup_steps = int(num_steps*warmup)
    decay_steps = int(num_steps*decay)
    stable_steps = num_steps-warmup-decay_steps

    def lr_lambda(step: int):
        if step < warmup_steps:
            return step/num_steps
        elif step < warmup_steps + stable_steps:
            return 1.0
        else:
            return 1-(step-warmup_steps-decay_steps)/decay_steps

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)