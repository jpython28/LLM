"""Trains a model according to hyperparameters from a config file, and logs results to a wandb project"""

import torch
import math
import wandb
import yaml
import argparse
import os
import uuid
import math
from torch import nn
from model import SmallLanguageModel
from data import WikiText103, OpenWebText, DollyChatDataset
from torch.utils.data import DataLoader
from time import perf_counter
from utils import model_summary, format_number, make_lr_scheduler, ModelCheckpoint

def evaluate(model: nn.Module, dataloader: DataLoader, loss_fn: nn.Module, device: str, num_tokens: int, autocast_dtype=torch.float16, use_amp=False) -> float:
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        total_loss = torch.tensor(0.0).to(device)
        tokens_seen = 0
        total_batches = 0
        while tokens_seen < num_tokens:
            for data in dataloader:
                x, y = data
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast(device_type=device, dtype=autocast_dtype, enabled=use_amp):
                    preds = model(x)
                    loss = loss_fn(preds.permute(0, 2, 1), y)
                total_loss += loss
                total_batches += 1
                tokens_seen += dataloader.batch_size*model.context_length
                if tokens_seen >= num_tokens: break
    if was_training:
        model.train()
    return total_loss.item()/total_batches

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=False)
parser.add_argument("--checkpoint", required=False)
parser.add_argument("--post_train", required=False, action="store_true")
args = parser.parse_args()

if bool(args.config) and bool(args.checkpoint):
    assert bool(args.post_train), "If you pass both a config and checkpoint, you must also use flag --post_train"
    using_checkpoint = False
    post_training = True
    checkpoint = ModelCheckpoint.from_file(args.checkpoint)
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
elif args.config:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        checkpoint = ModelCheckpoint(config=config, model_path=f"models/{config["train"]["run_name"]}_best_model.pt", optim_path=f"models/{config["train"]["run_name"]}_best_optim.pt", wandb_id=str(uuid.uuid4()))
    using_checkpoint, post_training = False, False
elif args.checkpoint:
    checkpoint = ModelCheckpoint.from_file(args.checkpoint)
    config = checkpoint.config
    using_checkpoint = True
    post_training = False
else:
    raise RuntimeError("You must pass a config or checkpoint")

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
batch_size = config["train"]["batch_size"]
peak_lr = config["train"]["peak_lr"]
seed = config["train"]["seed"]
validate_freq = config["train"]["validate_freq"]
validation_tokens = config["train"]["validate_tokens"]
test_tokens = config["train"]["test_tokens"]
warmup = config["train"]["warmup"]
decay = config["train"]["decay"]
final_lr_proportion = config["train"]["final_lr_proportion"]
grad_acc_batches = config["train"]["grad_acc_batches"]
context_length = config["model"]["context_length"]
vocab_size = config["model"]["vocab_size"]
num_layers = config["model"]["num_layers"]
d_model = config["model"]["d_model"]
d_feedforward = config["model"]["d_feedforward"]
num_heads = config["model"]["num_heads"]

assert "num_epochs" in config["train"].keys() ^ "num_tokens", "Config must either contain num_epochs or num_tokens, not both."
if "num_tokens" in config["train"].keys():
    total_tokens = config["train"]["num_tokens"]
    total_epochs = None
else:
    total_epochs = config["train"]["num_epochs"]
    total_tokens = None


torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
print("\n".join([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))


model = SmallLanguageModel(context_length=context_length,
                vocab_size=vocab_size,
                n=num_layers,
                d_model=d_model,
                d_ff=d_feedforward,
                h=num_heads,
                )
if not os.path.exists("models"):
    os.mkdir("models")
if not os.path.exists("checkpoints"):
    os.mkdir("checkpoints")
if using_checkpoint or post_training:
    with open(checkpoint.model_path, "rb") as f:
        loaded_state_dict = torch.load(f, map_location=device)
    model.load_state_dict(loaded_state_dict)
model.to(device)

if not using_checkpoint and total_tokens == "optimal":
    total_tokens = model.trainable_params*20

if not os.path.exists("tokenizers"):
    os.mkdir("tokenizers") 
train_data = DollyChatDataset(
                    split="train",
                    context_length=context_length,
                    vocab_size=vocab_size,
                    run_name=run_name,
                    tokenizer_path=f"tokenizers/post_train_slm_v2_tokenizer.json"
                    )
validation_data = DollyChatDataset(
                    split="validation",
                    context_length=context_length,
                    vocab_size=vocab_size,
                    run_name=run_name,
                    tokenizer_path=f"tokenizers/post_train_slm_v2_tokenizer.json"
                    )
test_data = DollyChatDataset(
                    split="test",
                    context_length=context_length,
                    vocab_size=vocab_size,
                    run_name=run_name,
                    tokenizer_path=f"tokenizers/post_train_slm_v2_tokenizer.json"
                    )
if total_tokens:
    num_steps = math.ceil(total_tokens/(grad_acc_batches*batch_size*context_length))
else:
    num_steps = total_epochs*math.ceil(len(train_data)/(batch_size*grad_acc_batches))

if isinstance(train_data, OpenWebText):
    if os.path.exists(f"data/{run_name}_openwebtext_permutation.pt"):
        full_permutation = torch.load(f"data/{run_name}_openwebtext_permutation.pt")
        permutation = full_permutation[checkpoint.total_steps*grad_acc_batches*batch_size-checkpoint.current_epoch*full_permutation.shape[0]:]
    else:
        assert not using_checkpoint, "Cannot load checkpoint without saved permutation file"
        full_permutation = permutation = torch.randperm(len(train_data))
        torch.save(permutation, f"data/{run_name}_openwebtext_permutation.pt")

train_loader = DataLoader(dataset=train_data,
                        batch_size=batch_size,
                        shuffle=False,
                        sampler=permutation if isinstance(train_data, OpenWebText) else None,
                        )
validation_loader = DataLoader(dataset=validation_data,
                        batch_size=batch_size,
                        shuffle=False,
                        drop_last=True,
                        )
test_loader = DataLoader(dataset=test_data,
                        batch_size=batch_size,
                        shuffle=False,
                        drop_last=True,
                        )

loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

decay_params = []
no_decay_params = []
for name, param in model.named_parameters():
    if "b_" in name or "norm" in name or "embed" in name:
        no_decay_params.append(param)
    else:
        decay_params.append(param)
optimizer = torch.optim.AdamW(
    params=[
        {
            "params": decay_params,
            "weight_decay": 0.1,
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
        }
    ],
    betas=[0.9, 0.95],
    eps=1e-8,
    lr=peak_lr
)
if using_checkpoint:
    with open(checkpoint.optim_path, "rb") as f:
        state_dict = torch.load(f)
    optimizer.load_state_dict(state_dict)

scheduler = make_lr_scheduler(
    optimizer=optimizer,
    num_steps=num_steps,
    warmup=warmup,
    decay=decay,
    final=final_lr_proportion,
    peak_lr=peak_lr,
    start_step=checkpoint.total_steps if using_checkpoint else -1
)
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
    id=checkpoint.wandb_id,
    resume="must" if using_checkpoint else "never"
)

print(model_summary(model))
print(f"|{"Mode":^10}|{"Tokens" if total_tokens else "Epoch":^20}|{"Batch":^10}|{"Loss":^10}|{"PPL":^20}|{"Time/Speed":^15}|{"LR":^10}|")

total_loss = torch.tensor(0.0).to(device)
batches_accumulated = 0
masked_tokens_accumulated = 0
train_start_time = perf_counter()
grad_batches_accumulated = 0
model.train()

while True:
    for batch_idx, data in enumerate(train_loader):
        x, y = data
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device, dtype=autocast_dtype, enabled=use_amp):
            preds = model(x)
            loss = loss_fn(preds.permute(0, 2, 1), y)/float(grad_acc_batches)
        grad_batches_accumulated += 1
        if use_amp and not use_bf16:
            scaler.scale(loss).backward()
            if grad_batches_accumulated >= grad_acc_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                            max_norm=1.0,
                                            )
                scaler.step(optimizer)
                scaler.update()
        else:
            loss.backward()
            if grad_batches_accumulated >= grad_acc_batches:
                torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                            max_norm=1.0,
                                            )
                optimizer.step()
        masked_tokens_accumulated += torch.count_nonzero(y == -1).item()
        if grad_batches_accumulated >= grad_acc_batches:
            scheduler.step()
            optimizer.zero_grad()
            grad_batches_accumulated = 0
            checkpoint.tokens_seen += grad_acc_batches * batch_size * context_length - (masked_tokens_accumulated + grad_acc_batches * batch_size * (context_length-y.shape[-1]))
            checkpoint.total_steps += 1
            masked_tokens_accumulated = 0
        total_loss += loss.detach()*grad_acc_batches
        batches_accumulated += 1
        if (batch_idx+1)%validate_freq==0:
            train_loss = total_loss.item()/batches_accumulated
            train_ppl = math.exp(train_loss)
            print(f"|{"TRAIN":^10}|{f"{format_number(checkpoint.tokens_seen)}/{format_number(total_tokens)}" if total_tokens else f"{format_number(checkpoint.current_epoch+1)}/{format_number(total_epochs)}":^20}|{f"{batch_idx+1}/{len(train_loader)}":^10}|{round(train_loss, 5):^10}|{format_number(train_ppl):^20}|{f"{round(batches_accumulated/(perf_counter()-train_start_time)*batch_size*context_length/1000.0, 2)}k tokens/s":^15}|{round(scheduler.get_last_lr()[0], 8):^10}|")
            validation_start_time = perf_counter()
            validation_loss = evaluate(model=model,
                                       dataloader=validation_loader,
                                       loss_fn=loss_fn,
                                       device=device,
                                       num_tokens=validation_tokens,
                                       autocast_dtype=autocast_dtype,
                                       use_amp=use_amp,
                                       )
            
            validation_ppl = math.exp(validation_loss)
            checkpoint.validation_loss = validation_loss
            checkpoint.train_loss = train_loss
            checkpoint.validation_ppl = validation_ppl
            checkpoint.train_ppl = train_ppl
            print(f"|{"VALID":^10}|{"":^20}|{"":^10}|{round(validation_loss, 5):^10}|{format_number(validation_ppl):^20}|{f"{round(perf_counter()-validation_start_time, 2)} s":^15}|{"":^10}|")
            run.log(
                {
                    "train/loss": train_loss,
                    "train/perplexity": min(train_ppl, 100_000), # Avoids high values affecting graph y-scale
                    "validation/loss": validation_loss,
                    "validation/perplexity": min(validation_ppl, 100_000),
                    "lr": scheduler.get_last_lr()[0],
                },
                step = checkpoint.tokens_seen
            )
            if validation_loss < checkpoint.best_validation_loss:
                checkpoint.best_validation_loss = validation_loss
                torch.save(model.state_dict(), f"models/{run_name}_best_model.pt")
                torch.save(optimizer.state_dict(), f"models/{run_name}_best_optim.pt")
                checkpoint.model_path = f"models/{run_name}_best_model.pt"
                checkpoint.optim_path = f"models/{run_name}_best_optim.pt"
                checkpoint.save(f"checkpoints/{run_name}_best_model.json")
            total_loss = torch.tensor(0.0).to(device)
            batches_accumulated = 0
            train_start_time = perf_counter()
            torch.save(model.state_dict(), f"models/{run_name}_model.pt")
            torch.save(optimizer.state_dict(), f"models/{run_name}_optim.pt")
            checkpoint.model_path = f"models/{run_name}_model.pt"
            checkpoint.optim_path = f"models/{run_name}_optim.pt"
            checkpoint.save(f"checkpoints/{run_name}_model.json")
        if total_tokens:
            if checkpoint.tokens_seen >= total_tokens:
                break
    checkpoint.current_epoch += 1
    if total_epochs:
        if checkpoint.current_epoch == total_epochs:
            break
    else:
        if checkpoint.tokens_seen >= total_tokens:
            break
    if isinstance(train_data, OpenWebText):
        train_loader = DataLoader(dataset=train_data,
                                batch_size=batch_size,
                                shuffle=False,
                                sampler=full_permutation,
                                )

model.load_state_dict(torch.load(f"models/{run_name}_best_model.pt", map_location=device))
test_loss = evaluate(model=model,
                     dataloader=test_loader,
                     loss_fn=loss_fn,
                     device=device,
                     num_tokens=test_tokens,
                     autocast_dtype=autocast_dtype,
                     use_amp=use_amp,
                     )
test_ppl = math.exp(test_loss)

run.summary["test/loss"] = test_loss
run.summary["test/perplexity"] = test_ppl

print(f"|{"TEST":^10}|{"":^20}|{"":^10}|{round(test_loss, 5):^10}|{round(test_ppl, 5):^20}|{"":^15}|")

artifact = wandb.Artifact(
    name=f"{run_name}-model",
    type="model",
    metadata={
        "best_validation_loss": checkpoint.best_validation_loss,
        "test_loss": test_loss,
        "test_perplexity": test_ppl,
    },
)
artifact.add_file(f"models/{run_name}_best_model.pt")
artifact.add_file(f"checkpoints/{run_name}_best_model.json")
run.log_artifact(artifact)
run.finish()