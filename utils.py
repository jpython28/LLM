import torch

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

def model_summary(model: torch.nn.Module, show_parameters: bool=False):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = f"""\n***MODEL SUMMARY***\nTotal Parameters: {format_number(total_params)}\nTrainable Parameters: {format_number(trainable_params)}\n"""
    if show_parameters:
        summary += "Parameter Summary:\n"
        for name, param in model.named_parameters():
            summary += f"{name}: {param.numel():,}\n"
    return summary