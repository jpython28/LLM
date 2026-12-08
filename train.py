"""Trains a model according to hyperparameters from a config file, and logs results to a wandb project"""

import torch
import math
import wandb
import yaml
import argparse
import os
from torch import nn
from model import ScribeLM
from data import WikiText103
from torch.utils.data import DataLoader
from time import perf_counter
from utils import model_summary

def evaluate(model: nn.Module, dataloader: DataLoader, loss_fn: nn.Module, device: str, autocast_dtype=torch.float16, use_amp=False) -> float:
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        total_loss = 0.0
        for data in dataloader:
            x, y = data
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device, dtype=autocast_dtype, enabled=use_amp):
                preds = model(x)
                loss = loss_fn(preds.permute(0, 2, 1), y)
            total_loss += loss.item()
    if was_training:
        model.train()
    return total_loss/len(dataloader)

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--model", required=False)
args = parser.parse_args()
with open(args.config, "r") as f:
    config = yaml.safe_load(f)

wandb_config_path = os.path.abspath(os.path.dirname(__file__))+"/configs/wandb.yaml"
if os.path.exists(wandb_config_path):
    with open(wandb_config_path, "r") as f:
        wandb_config = yaml.safe_load(f)
    use_wandb = wandb_config["wandb"]["enabled"]
    wandb_entity = wandb_config["wandb"]["entity"]
    wandb_project = wandb_config["wandb"]["project"]
else:
    print(f"wandb config not found at {wandb_config_path}, not logging to wanb.")
    use_wandb = False
    wandb_entity = None
    wandb_project = None

run_name = config["train"]["run_name"]
num_steps = config["train"]["num_steps"]
batch_size = config["train"]["batch_size"]
lr = config["train"]["lr"]
seed = config["train"]["seed"]
validate_freq = config["train"]["validate_freq"]
warmup_pct = config["train"]["warmup_pct"]
grad_acc_steps = config["train"]["grad_acc_steps"]
context_length = config["model"]["context_length"]
vocab_size = config["model"]["vocab_size"]
num_layers = config["model"]["num_layers"]
d_model = config["model"]["d_model"]
d_feedforward = config["model"]["d_feedforward"]
num_heads = config["model"]["num_heads"]

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

if not os.path.exists("tokenizers"):
    os.mkdir("tokenizers") 
train_data = WikiText103(
                    split="train",
                    context_length=context_length,
                    vocab_size=vocab_size,
                    run_name=run_name
                    )
validation_data = WikiText103(
                    split="validation",
                    context_length=context_length,
                    vocab_size=vocab_size,
                    run_name=run_name
                    )
test_data = WikiText103(
                    split="test",
                    context_length=context_length,
                    vocab_size=vocab_size,
                    run_name=run_name
                    )
train_loader = DataLoader(dataset=train_data,
                        batch_size=batch_size,
                        shuffle=True,
                        )
validation_loader = DataLoader(dataset=validation_data,
                        batch_size=batch_size,
                        shuffle=False,
                        )
test_loader = DataLoader(dataset=test_data,
                        batch_size=batch_size,
                        shuffle=False,
                        )

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
print("\n".join([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))

model = ScribeLM(context_length=context_length,
                vocab_size=vocab_size,
                n=num_layers,
                d_model=d_model,
                d_ff=d_feedforward,
                h=num_heads,
                )
if not os.path.exists("models"):
    os.mkdir("models")
if args.model:
    with open(args.model, "rb") as f:
        loaded_state_dict = torch.load(f, map_location=device)
    model.load_state_dict(loaded_state_dict)
model.to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimizer, 
                                                max_lr=lr, 
                                                total_steps=num_steps,
                                                pct_start=warmup_pct)
scaler = torch.amp.GradScaler(device=device)
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
if not use_bf16:
    print("Warning: bfloat16 not supported")
use_amp = device == "cuda"
autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16

run = wandb.init(
    entity=wandb_entity,
    project=wandb_project,
    name=run_name,
    config=config,
    mode = "online" if use_wandb else "disabled",
)

print(model_summary(model))
print(f"|{"Mode":^10}|{"Step":^20}|{"Epoch":^10}|{"Batch":^10}|{"Loss":^10}|{"PPL":^20}|{"TIME":^15}|")

total_steps = 0
total_loss = 0
total_epochs = 0
best_val_loss = model.validation_loss
steps_accumulated = 0
train_start_time = perf_counter()
grad_steps_accumulated = 0
model.train()

while total_steps < num_steps:
    total_epochs += 1
    for batch_idx, data in enumerate(train_loader):
        x, y = data
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device, dtype=autocast_dtype, enabled=use_amp):
            preds = model(x)
            loss = loss_fn(preds.permute(0, 2, 1), y)/float(grad_acc_steps)
        grad_steps_accumulated += 1
        if use_amp and not use_bf16:
            scaler.scale(loss).backward()
            if grad_steps_accumulated >= grad_acc_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                            max_norm=1.0,
                                            )
                scaler.step(optimizer)
                scaler.update()
        else:
            loss.backward()
            if grad_steps_accumulated >= grad_acc_steps:
                torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                            max_norm=1.0,
                                            )
                optimizer.step()
        if grad_steps_accumulated >= grad_acc_steps:
            scheduler.step()
            optimizer.zero_grad()
        total_loss += loss.item()
        total_steps += 1
        model.total_steps += 1
        steps_accumulated += 1
        if (batch_idx+1)%validate_freq==0:
            train_loss = total_loss/steps_accumulated
            train_ppl = math.exp(train_loss)
            print(f"|{"TRAIN":^10}|{f"{total_steps}/{num_steps}":^20}|{total_epochs:^10}|{f"{batch_idx+1}/{len(train_loader)}":^10}|{round(train_loss, 5):^10}|{round(train_ppl, 5):^20}|{f"{round(steps_accumulated/(perf_counter()-train_start_time)*grad_acc_steps*batch_size*context_length/1000.0, 2)}k tokens/s":^15}|")
            validation_start_time = perf_counter()
            validation_loss = evaluate(model=model,
                                       dataloader=validation_loader,
                                       loss_fn=loss_fn,
                                       device=device,
                                       autocast_dtype=autocast_dtype,
                                       use_amp=use_amp,
                                       )
            model.validation_loss = torch.tensor(validation_loss, dtype=torch.float)
            model.train_loss = torch.tensor(train_loss, dtype=torch.float)
            if validation_loss < best_val_loss:
                best_val_loss = validation_loss
                torch.save(model.state_dict(), f"models/{run_name}_best_model.pt")
            validation_ppl = math.exp(validation_loss)
            print(f"|{"VALID":^10}|{"":^20}|{"":^10}|{"":^10}|{round(validation_loss, 5):^10}|{round(validation_ppl, 5):^20}|{f"{round(perf_counter()-validation_start_time, 2)} s":^15}|")
            run.log(
                {
                    "train/loss": train_loss,
                    "train/perplexity": min(train_ppl, 100_000), # Avoids high values affecting graph y-scale
                    "validation/loss": validation_loss,
                    "validation/perplexity": min(validation_ppl, 100_000),
                    "lr": scheduler.get_last_lr()[0],
                },
                step = total_steps
            )
            total_loss = 0.0
            steps_accumulated = 0
            train_start_time = perf_counter()
        if total_steps >= num_steps:
            break

model.load_state_dict(torch.load(f"models/{run_name}_best_model.pt", map_location=device))
test_loss = evaluate(model=model,
                     dataloader=test_loader,
                     loss_fn=loss_fn,
                     device=device,
                     autocast_dtype=autocast_dtype,
                     use_amp=use_amp,
                     )
test_ppl = math.exp(test_loss)

run.summary["test/loss"] = test_loss
run.summary["test/perplexity"] = test_ppl

print(f"|{"TEST":^10}|{"":^20}|{"":^10}|{"":^10}|{round(test_loss, 5):^10}|{round(test_ppl, 5):^20}|{"":^15}|")

artifact = wandb.Artifact(
    name=f"{run_name}-model",
    type="model",
    metadata={
        "best_validation_loss": best_val_loss,
        "test_loss": test_loss,
        "test_perplexity": test_ppl,
    },
)
artifact.add_file(f"models/{run_name}_best_model.pt")
run.log_artifact(artifact)
run.finish()