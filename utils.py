import torch
import json
import yaml
import uuid
from torch import nn
from model import SmallLanguageModel
from tokenizers import Tokenizer
from pathlib import Path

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
    assert warmup >= 0 and warmup <= 1, "warmup must be proportion between 0 and 1"
    assert decay >= 0 and decay <= 1, "decay must be proportion between 0 and 1"
    assert final >= 0 and final <= 1, "final must be proportion between 0 and 1"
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
        new = ModelCheckpoint(json_data["config"], model_path=json_data["model_path"], optim_path=json_data["optim_path"], wandb_id=json_data["wandb_id"])
        new.tokens_seen = json_data["tokens_seen"]
        new.total_steps = json_data["total_steps"]
        new.current_epoch = json_data["current_epoch"]
        new.train_loss = json_data["train_loss"]
        new.train_ppl = json_data["train_ppl"]
        new.validation_loss = json_data["validation_loss"]
        new.validation_ppl = json_data["validation_ppl"]
        new.best_validation_loss = json_data["best_validation_loss"]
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

    def save_config(self, path: str):
        with open(path, "w") as f:
            yaml.safe_dump(self.config, f)

    def reset_for_post_train(self):
        self.tokens_seen = 0
        self.total_steps = 0
        self.current_epoch = 0
        self.train_loss = None
        self.validation_loss = None
        self.train_ppl = None
        self.validation_ppl = None
        self.best_validation_loss = float("inf")
        self.wandb_id = str(uuid.uuid4())

def prepare_for_post_training(model_path: str, checkpoint_path: str, tokenizer_path: str, new_special_tokens: list=[]):
    model_save_path = Path(model_path)
    model_save_path = model_save_path.with_name(f"post_train_prep_{model_save_path.name}")
    checkpoint_save_path = Path(checkpoint_path)
    checkpoint_save_path = checkpoint_save_path.with_name(f"post_train_{checkpoint_save_path.name}")
    tokenizer_save_path = Path(tokenizer_path)
    tokenizer_save_path = tokenizer_save_path.with_name(f"post_train_{tokenizer_save_path.name}")
    checkpoint = ModelCheckpoint.from_file(checkpoint_path)
    config = checkpoint.config
    model = SmallLanguageModel(
        context_length=config["model"]["context_length"],
        vocab_size=config["model"]["vocab_size"],
        n=config["model"]["num_layers"],
        d_model=config["model"]["d_model"],
        d_ff=config["model"]["d_feedforward"],
        h=config["model"]["num_heads"]
    )
    with open(model_path, "rb") as f:
        state_dict = torch.load(f)
    model.load_state_dict(state_dict)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.add_special_tokens(new_special_tokens)
    embedding = model.embedding.weight
    new_embedding = torch.concat((embedding, torch.mean(embedding, dim=0).repeat((len(new_special_tokens), 1))), dim=0)
    assert new_embedding.shape == (model.vocab_size+len(new_special_tokens), model.d_model)
    model.embedding.weight = nn.Parameter(new_embedding, requires_grad=True)
    model.vocab_size += len(new_special_tokens)
    checkpoint.config["model"]["vocab_size"] += len(new_special_tokens)
    checkpoint.model_path = str(model_save_path)
    checkpoint.optim_path = None
    checkpoint.reset_for_post_train()
    checkpoint.save(str(checkpoint_save_path))
    torch.save(model.state_dict(), str(model_save_path))
    tokenizer.save(str(tokenizer_save_path))

def chat_dict_to_str(chat_dict: list[dict], new_message: str, user_token="<|user|>", assistant_token="<|assistant|>", end_token="<|end|>"):
    chat_text = ""
    for message in chat_dict:
        if message["role"] == "user":
            chat_text += user_token+message["content"][0]["text"]+end_token
        elif message["role"] == "assistant":
            chat_text += assistant_token+message["content"][0]["text"]+end_token
        else:
            raise ValueError
    chat_text += user_token+new_message+end_token+"<|assistant|>"
    return chat_text
        