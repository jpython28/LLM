import torch

def model_summary(model: torch.nn.Module, show_parameters: bool=False):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = f"""\n***MODEL SUMMARY***\nTotal Parameters: {int(total_params/(10**6))}M\nTrainable Parameters: {int(trainable_params/(10**6))}M\n"""
    if show_parameters:
        summary += "Parameter Summary:\n"
        for name, param in model.named_parameters():
            summary += f"{name}: {param.numel():,}\n"
    return summary