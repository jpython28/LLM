import torch
import os
import argparse
import yaml
import gradio as gr
from model import SmallLanguageModel
from tokenizers import Tokenizer
from utils import model_summary, chat_dict_to_str

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", required=True)
parser.add_argument("-m", "--model", required=True)
parser.add_argument("-t", "--tokenizer", required=True)
args = parser.parse_args()

assert os.path.exists(args.config), f"Config path {args.config} does not exist."

with open(args.config, "r") as f:
    config = yaml.safe_load(f)

run_name = config["train"]["run_name"]
context_length = config["model"]["context_length"]
vocab_size = config["model"]["vocab_size"]
num_layers = config["model"]["num_layers"]
d_model = config["model"]["d_model"]
d_feedforward = config["model"]["d_feedforward"]
num_heads = config["model"]["num_heads"]

tokenizer = Tokenizer.from_file(args.tokenizer)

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
print(model_summary(model))

def generate_response(message: str, history: list[dict], temperature: float, max_tokens: int, topk: int, repetition_penalty: float):
    input_text = chat_dict_to_str(history, message)
    print(input_text)
    tokens = tokenizer.encode(input_text).ids
    prompt_len = len(tokens)
    while len(tokens)-prompt_len < int(max_tokens):
        logits = model(torch.tensor(tokens, dtype=torch.int).to(device))[0, -1, :]
        for idx in tokens:
            logits[idx] = logits[idx]*repetition_penalty
        probs = torch.softmax(logits/float(temperature), dim=-1)
        top_k, top_k_idxs = probs.topk(int(topk))
        token = top_k_idxs[torch.multinomial(top_k, 1)[0]]
        if tokenizer.decode([token], skip_special_tokens=False) == "<|end|>":
            print("ENDED")
            break
        tokens.append(token)
    return tokenizer.decode(tokens, skip_special_tokens=False).split("<|assistant|>")[-1]

chat_interface = gr.ChatInterface(
    fn=generate_response,
    additional_inputs=[
        gr.Slider(
            minimum=0.1,
            maximum=1.0,
            value=0.7,
            step=0.01,
            label="temperature"
        ),
        gr.Slider(
            minimum=1,
            maximum=2048,
            value=256,
            step=1,
            label="max_tokens"
        ),
        gr.Slider(
            minimum=1,
            maximum=model.vocab_size,
            value=256,
            step=1,
            label="top_k"
        ),
        gr.Slider(
            minimum=0.0,
            maximum=1.0,
            value=0.9,
            step=0.01,
            label="repetition_penalty"
        ),
    ]
)
chat_interface.launch()