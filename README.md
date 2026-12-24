# ChatSLM
A Small Language Model (SLM) is essentially the architecture of a Large Language Model (LLM) like those behind ChatGPT and Claude, scaled down to a size suitable for experimentation on a local PC.
## Goal
The goal of ChatSLM is to design and train an SLM that is capable of basic conversation, entirely on a personal computer with a consumer GPU.
## Original Plan
1. Build a transformer architecture from scratch.
3. Train it on a suitably large corpus.
4. Fine tune it on chat data.
## Original Architecture/Training decisions
 - ### Model
   - Decoder only architecture
   - Multiheaded Attention
   - Weight tying on embedding/unembedding matrix to reduce model size
   - Xavier initialization on Q, K, V, and O weight matricies
 - ### Training
   - Learning rate warmup/decay
   - Cross entropy loss
   - AdamW Optimizer
   - Automatic Mixed Precision and bfloat16 when possible
   - Gradient clipping
   - Data separated into non-overlapping chunks
   - Separate train, validation, and test splits
## Progress/Obstacles
- Built a transformer from scratch with PyTorch, without the help of PyTorch's scaled_dot_product_attention or MultiHeadedAttention.
- Trained it on WikiText-103, a collection of Wikipedia articles.
 - ### First Configuration
   - Used the GPT2 tokenizer
   - Trained for ~150k steps
   - Full configuration at [configs/slm_v1.yaml](https://github.com/jpython28/LLM/blob/main/configs/slm_v1.yaml)
 - ### Result
   - The resulting model was able to reproduce (mostly) grammatically correct wikipedia articles, but due to the short context window and small model, its generation was almost completely hallucinated.
 - ### Changes
   - I realized that the majority of the model's parameters were in the embedding/unembedding matrix, even though weight tying was implemented. This was because the size of the matrix scales linearly with the vocabulary size, and the GPT2 tokenizer has a vocabulary size of ~50k tokens, which is relatively large compared to the rest of the model. I fixed this by training my own Byte Pair Encoder with a vocab size of ~16k.
   - This decreased the model's size significantly, allowing me to increase the model's depth from 6 layers to 12. I chose to make the model deeper instead of wider because I already had an embedding dimension of 512, and 8 heads, making the per-head embedding dimension 64, which is already sufficient for my small model.
   - Switched to PreNorm instead of PostNorm to improve training stability on the deeper configuration
   - Decided to start measuring training progress with tokens seen instead of gradient steps.
   - Decided to increase context length to 1024 (from 512) to improve output cohesiveness. This caused the amount of VRAM necessary for training to outgrow my consumer GPU. Instead switching to cloud compute, which would deviate from the goal of the project, I implemented gradient accumulation to reduce VRAM usage.
   - Decided that WikiText-103 data was not diverse enough for a chat model, as it is solely composed of wikipedia article.
   - Switched to OpenWebText, a collection of over 10 million HTML pages, scraped from URLs on Reddit.
   - Decided that peak LR of 0.0003 was too conservative for am odel of this size, and increased to 0.001.
   - Switched from `OneCycleLR` to custom warmup-stable-decay scheduler to support a longer training run.
   - Changed AdamW hyperparameters to standards for LLMs.
   - Changed weight initialization to normal distribution with standard STDs.
   - Changed checkpointing structure so LR schedule can be resumed properly.
   - Started logging runs to Weights and Biases
- ### Second Configuration
  - BPE tokenizer trained on train split of dataset
  - 12 layers
  - 1024 token context window
  - Gradient accumulation
  - OpenWebText
  - Full configuration at [configs/slm_v2.yaml](https://github.com/jpython28/LLM/blob/main/configs/slm_v2.yaml)
- ### Results
