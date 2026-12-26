# ChatSLM
A Small Language Model (SLM) is essentially the architecture of a Large Language Model (LLM) like those behind ChatGPT and Claude, scaled down to a size suitable for experimentation on a local PC.
## Goal
The goal of ChatSLM is to design, train, and fine tune an SLM that is capable of basic conversation, entirely on a personal computer with a consumer GPU.
## Original Plan
1. Build a transformer architecture from scratch.
3. Train it on a suitably large corpus.
4. Fine tune it on chat data.
## Local PC Specs
 - GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 12GB VRAM
 - CPU: Intel Core Ultra 9 290HX Plus
 - RAM: 32GB DDR5
 - Disk: 1TB NVMe SSD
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
 - ### First Configuration: SLM V1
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
- ### Second Configuration: SLM V2
  - Tokenizer: BPE tokenizer trained on train split of dataset
  - Duration: 5B tokens seen
  - Dataset: OpenWebText
  - Full configuration at [configs/slm_v2.yaml](https://github.com/jpython28/LLM/blob/main/configs/slm_v2.yaml)
- ### Results:
  - The 5B token run took 1d 4h 45m.
  - SLM V2 reached a test perplexity of 21.827.
  - Train perplexity finished at 21.865, meaning there was no overfitting/data leakage. This was expected, because the training didn't finish a single epoch.
  - Training graphs were showed stable learning curves.
  - The model showed fast improvement for the first ~1B tokens, then steadily improved while the learning rate was constant. During the learning rate decay period, the model improved quickly as it "settled" into a local minimum

  <img src="images\train_perplexity.png" width="500">
  <img src="images\validation_perplexity.png" width="500">

  - When tested in inference, the model showed semi-coherent generation, and was occasionally able to stay on topic. Most output was far from factual, but it produced convincing hallucinations. 
  - Here is some generation (temperature=0.7, multiplicative repetition penalty):

Prompt:

> The capital of France is

Completion: 

> The capital of France is still an afterthought for the current occupant of the presidency.
> The national party has been “basically a weirdo” for many years. But it’s part and parcel of their brand, the party that oscillates between its liberalism and Brexit preferences—and that’s why they chose to vote for them, too:
> “We have no credibility with our own message-reading, part and parcel of our party’s message-by-practice strategy.” (Sources close to the NDPA said this line was incorrect.)...

Prompt:

> Alice has 3 apples. She gives 1 apple to Bob, and then buys 2 more. Now Alice has

Completion: 

> Alice has 3 apples. She gives 1 apple to Bob, and then buys 2 more. Now Alice has 3 apples, and second apple to Bob. Bob smits, skips the first one of them, and finally gets the last one. That’s when someone decides that her book is wrong: she’s a gay lesbian who calls herself “Bob” in order to be gay in her workouts. They give their book on the same day as Bob, but have no way of getting it back into print if they want it for sale again at a discounted price...

  - As demonstrated by the model's generation, it tends politics, sexuality, race, and profanity. To understand why this happened, it is important to understand how the data for OpenWebText was collected.
    - OpenWebText is a collection of text scraped from websites.
    - These websites are URLs from Reddit posts with 3 or more upvotes.
    - The community of Reddit generally focuses on topics like politics, sexuality, race, and profanity, and this is reflected in the data of OpenWebText.
  - Given this information, it is no surprise that SLM V2 reflects these tendencies in its output.

## Post Training: Supervised Fine Tuning
