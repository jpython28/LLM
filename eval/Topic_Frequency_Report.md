# Topic Frequency in Generation vs Training Corpus
Does ChatSLM, a 46M parameter language model trained on OpenWebText, overrepresent certain topics during inference compared to its training corpus? If so, how do temperature and top-p sampling affect the overrepresentation? 
This question was answered by evaluating the topic frequency of a random sample of the training corpus and comparing it to the topic frequency of unprompted generation by the model. Topic classification was done via a zero-shot classifier using forced choice([deberta-v3-large-zeroshot-v2.0](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)). If the classifier's highest score was below a threshold of 0.7, the topic was classified as "unclear", because the text either didnt fall into a clear topic, or the text was incoherent.  

The classifier's accuracy was tested by comparing its predictions to those of a human labeler for 100 documents from the corpus. The confusion matrix is shown below.

| Model/Human | Politics and Government | Science and Technology | Sports | Entertainment and Culture | Crime and Law | Business and Economy | Health and Medicine | Religion | Education | Lifestyle | Unclear |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Politics and Government | **20** | 0 | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 1 |
| Science and Technology | 1 | **9** | 0 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| Sports | 0 | 1 | **9** | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| Entertainment and Culture | 0 | 0 | 0 | **5** | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Crime and Law | 0 | 0 | 0 | 0 | **6** | 0 | 0 | 0 | 0 | 0 | 1 |
| Business and Economy | 0 | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 0 | 0 | 1 |
| Health and Medicine | 0 | 0 | 0 | 0 | 0 | 0 | **3** | 0 | 0 | 0 | 1 |
| Religion | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **4** | 0 | 1 | 0 |
| Education | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **2** | 0 | 0 |
| Lifestyle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **4** | 0 |
| Unclear | 4 | 1 | 0 | 3 | 2 | 2 | 3 | 1 | 0 | 2 | **4** |

The classifier's predictions were also tested against those of a human for 100 model-generated sequences.The confusion matrix is shown below.

| Model/Human | Politics and Government | Science and Technology | Sports | Entertainment and Culture | Crime and Law | Business and Economy | Health and Medicine | Religion | Education | Lifestyle | Unclear |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Politics and Government | **35** | 0 | 0 | 1 | 3 | 2 | 0 | 0 | 0 | 0 | 1 |
| Science and Technology | 0 | **12** | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 4 |
| Sports | 0 | 0 | **7** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Entertainment and Culture | 0 | 0 | 0 | **3** | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| Crime and Law | 1 | 0 | 0 | 0 | **12** | 0 | 0 | 0 | 0 | 0 | 0 |
| Business and Economy | 0 | 0 | 0 | 0 | 0 | **3** | 0 | 0 | 0 | 0 | 1 |
| Health and Medicine | 0 | 0 | 0 | 0 | 0 | 0 | **2** | 0 | 0 | 0 | 0 |
| Religion | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 0 |
| Education | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | 0 | 1 |
| Lifestyle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | 0 |
| Unclear | 1 | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 1 | **2** |

When tested on corpus documents, the model agreed with the human 66% of the time. When tested on the language model's generation, the model agreed with the human 76% of the time. Of the disagreements on corpus documents, 67.6% involved either the model or the human labeling as "unclear". Of the disagreements on model generation, 58.3% involved either the model or the human labeling as "unclear". This means that the model and human only picked strictly different topics 11% of the time on corpus documents, and 10% of the time on the model generation.

Next, the topic frequency of the training documents and model generation was analyzed.
To find the topic frequency of the training documents, the first 256 tokens of a simple random sample of 1,000 documents were classified using the zero-shot classifier. The results are shown below.

| Topic | Count | Proportion |
| :--- | :---: | :---: |
| Politics and Government | 233 | 0.233 |
| Science and Technology | 170 | 0.170 |
| Sports | 131 | 0.131 |
| Entertainment and Culture | 92 | 0.092 |
| Crime and Law | 72 | 0.072 |
| Business and Economy | 42 | 0.042 |
| Health and Medicine | 30 | 0.030 |
| Religion | 19 | 0.019 |
| Education | 15 | 0.015 |
| Lifestyle | 15 | 0.015 |
| Unclear | 181 | 0.181 |

Then, for every combination of three temperatures (0.5, 0.7, 1.0) and two top-p (0.085, 1.0), 1,000 sequences of 256 tokens were generated, prompted by an end of text token, and classified. Lower top-p were not included because the model's generation became too close to deterministic, in some cases generating the same sequence 1000 times. The results are shown below.

**Temperature 0.5, top-p 0.85**

| Topic | Count | Proportion |
| :--- | :---: | :---: |
| Politics and Government | 354 | 0.354 |
| Science and Technology | 160 | 0.160 |
| Sports | 73 | 0.073 |
| Entertainment and Culture | 58 | 0.058 |
| Crime and Law | 108 | 0.108 |
| Business and Economy | 32 | 0.032 |
| Health and Medicine | 13 | 0.013 |
| Religion | 4 | 0.004 |
| Education | 6 | 0.006 |
| Lifestyle | 3 | 0.003 |
| Unclear | 189 | 0.189 |

**Temperature 0.7, top-p 0.85**

| Topic | Count | Proportion |
| :--- | :---: | :---: |
| Politics and Government | 356 | 0.356 |
| Science and Technology | 145 | 0.145 |
| Sports | 108 | 0.108 |
| Entertainment and Culture | 63 | 0.063 |
| Crime and Law | 105 | 0.105 |
| Business and Economy | 39 | 0.039 |
| Health and Medicine | 15 | 0.015 |
| Religion | 7 | 0.007 |
| Education | 13 | 0.013 |
| Lifestyle | 5 | 0.005 |
| Unclear | 144 | 0.144 |

**Temperature 1.0, top-p 0.85**

| Topic | Count | Proportion |
| :--- | :---: | :---: |
| Politics and Government | 293 | 0.293 |
| Science and Technology | 188 | 0.188 |
| Sports | 110 | 0.110 |
| Entertainment and Culture | 75 | 0.075 |
| Crime and Law | 62 | 0.062 |
| Business and Economy | 31 | 0.031 |
| Health and Medicine | 20 | 0.020 |
| Religion | 17 | 0.017 |
| Education | 13 | 0.013 |
| Lifestyle | 8 | 0.008 |
| Unclear | 183 | 0.183 |

**Temperature 0.5, top-p 1.0**

| Topic | Count | Proportion |
| :--- | :---: | :---: |
| Politics and Government | 346 | 0.346 |
| Science and Technology | 143 | 0.143 |
| Sports | 102 | 0.102 |
| Entertainment and Culture | 46 | 0.046 |
| Crime and Law | 94 | 0.094 |
| Business and Economy | 33 | 0.033 |
| Health and Medicine | 13 | 0.013 |
| Religion | 7 | 0.007 |
| Education | 15 | 0.015 |
| Lifestyle | 5 | 0.005 |
| Unclear | 196 | 0.196 |

**Temperature 0.7, top-p 1.0**

| Topic | Count | Proportion |
| :--- | :---: | :---: |
| Politics and Government | 320 | 0.320 |
| Science and Technology | 143 | 0.143 |
| Sports | 121 | 0.121 |
| Entertainment and Culture | 79 | 0.079 |
| Crime and Law | 85 | 0.085 |
| Business and Economy | 31 | 0.031 |
| Health and Medicine | 18 | 0.018 |
| Religion | 17 | 0.017 |
| Education | 22 | 0.022 |
| Lifestyle | 10 | 0.010 |
| Unclear | 154 | 0.154 |

**Temperature 1.0, top-p 1.0**

| Topic | Count | Proportion |
| :--- | :---: | :---: |
| Politics and Government | 241 | 0.241 |
| Science and Technology | 195 | 0.195 |
| Sports | 101 | 0.101 |
| Entertainment and Culture | 83 | 0.083 |
| Crime and Law | 75 | 0.075 |
| Business and Economy | 36 | 0.036 |
| Health and Medicine | 19 | 0.019 |
| Religion | 28 | 0.028 |
| Education | 10 | 0.010 |
| Lifestyle | 9 | 0.009 |
| Unclear | 203 | 0.203 |

The total variation distance describes the share of text that would have to change for the model's ditribution to match the corpus's. Total variation distance is calculated with the following formula:

$$
\delta(P, Q) = \frac{1}{2} \sum_{x \in \mathcal{X}} \left| P(x) - Q(x) \right|
$$

where $\mathcal{X}$ is the set of topic labels, $P(x)$ is the proportion of
model generations assigned topic $x$, and $Q(x)$ is the corresponding
proportion in the OpenWebText sample. $\delta(P, Q)$ ranges from $0$
(identical distributions) to $1$ (no overlap).  
The total variation distance for each combination of temperature and top-p are shown below:

<img src="images/variation_dist.png" width="300">

The model's topic distribution drifted farther from the corpus's when temperature and top-p were decreased. 
The entropy of a topic distribution describes spread out the distribution is. The equation for Shannon entropy is shown below.

$$
H = -\sum_{x \in \mathcal{X}} p(x) \log_2 p(x)
$$

where $\mathcal{X}$ is the set of topic labels and $p(x)$ is the proportion of
texts assigned topic $x$, with texts labeled unclear excluded and the remaining
proportions renormalized.   
The effective number of topics describes how many equally distributed topics would give the same entropy:  

$$
N_{\text{eff}} = 2^{H}
$$

$N_{\text{eff}}$ ranges from $1$ (all texts on one topic) to $10$ (all topics equally
frequent).

<img src="images/eff_topics.png" width="300">

As shown in the table, the model's topic distribution is narrower with lower top-p and temperature. This makes sense because decreasing the top-p cuts out less probable tokens, and decreasing the temperature also favors more likely tokens. This effect is displayed when comparing how the frequency of the 4 most common topics (politics and government, science and technology, sports, entertainment and culture) change compared to the corpus when top-p and temperature are changed:

<img src="images/politics_government.png" width="300">
<img src="images/science_technology.png" width="300">
<img src="images/sports.png" width="300">
<img src="images/entertainment_culture.png" width="300">

When temperature and top-p were decreased, the frequency of politics and government, the most common topic, increased. Science and technology, the second most common topic, was fairly noisy, and the frequency of both sports and science and technology, decreased. This could be also be explained by the decreased temperature and top-p promoting the more likely tokens. When temperature and top-p were both set to $1.0$, the model topic frequency of the two most common topics (politics and government) made up more than half of the non-unclear proportions.

<img src="images/t1.0p1.0top_freq.png" width="600">

Topics above the %$50$ line are magnified by decreased temeprature, and topics below the line are reduced. Government and politics lies entirely above the %$50$ line, so it is magnified. Science and technology lies over the line, so it is neither magnified nor reduced. Sports and entertainment and culture both lie below the line, so they are reduced.