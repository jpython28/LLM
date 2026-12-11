import torch
import os
import argparse
import yaml
from model import ScribeLM
from tokenizers import Tokenizer
from utils import model_summary

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", required=True)
parser.add_argument("-t", "--tokens", required=True)
parser.add_argument("-m", "--model", required=True)
parser.add_argument("--temp", required=True)
parser.add_argument("prompt")
args = parser.parse_args()

assert os.path.exists(args.config), f"Config path {args.config} does not exist."

with open(args.config, "r") as f:
    config = yaml.safe_load(f)

run_name = config["train"]["run_name"]
num_steps = config["train"]["num_steps"]
batch_size = config["train"]["batch_size"]
lr = config["train"]["lr"]
seed = config["train"]["seed"]
validate_freq = config["train"]["validate_freq"]
warmup_pct = config["train"]["warmup_pct"]
context_length = config["model"]["context_length"]
vocab_size = config["model"]["vocab_size"]
num_layers = config["model"]["num_layers"]
d_model = config["model"]["d_model"]
d_feedforward = config["model"]["d_feedforward"]
num_heads = config["model"]["num_heads"]

tokenizer = Tokenizer.from_file("tokenizers/test_tokenizer.json")

device = "cpu"#"cuda" if torch.cuda.is_available() else "cpu"

model = SmallLanguageModel(context_length=context_length,
                vocab_size=vocab_size,
                n=num_layers,
                d_model=d_model,
                d_ff=d_feedforward,
                h=num_heads,
                )

with open(args.model, "rb") as f:
    state_dict = torch.load(f, map_location=device)
model.load_state_dict(state_dict)

model.to(device)

tokens = tokenizer.encode(args.prompt).ids

print(model_summary(model))

while len(tokens) < int(args.tokens):
    probs = model(torch.tensor(tokens, dtype=torch.int).to(device))[0, -1, :]
    tokens.append(torch.multinomial(torch.softmax(probs/float(args.temp), dim=-1), 1)[0])

print(torch.bincount(torch.tensor(tokens, dtype=torch.int)).max())
print(tokenizer.decode(tokens))