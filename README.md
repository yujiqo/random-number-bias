# 17 the top llm pick

a small educational project. ask a chat model "pick a random number from 1 to 30" and it often says 17. why? this repo tries to answer that with a small experiment you can run on a laptop CPU.

the claim that big chat models prefer 17 is the starting question here, not something this repo measures. see [sources](#sources) for what others found.

## the idea in short

a language model is trained to copy the distribution of text it has seen. and humans are bad at being random: when asked for a random number, some answers are much more popular than others. so a model trained on human text learns the same bias. then two more things make the bias stronger:

1. low temperature. at temperature 0 (greedy decoding) the model always returns its single most likely answer. a small preference (15% vs 10%) turns into 100%.
2. instruction tuning (NOT TESTED HERE). chat models are tuned to give one "best" answer, which makes their distribution sharper than the base model's.

## hypotheses

- h1: a model trained on human answers copies the human bias.
- h2: lower temperature makes the bias stronger; greedy decoding always gives the top answer.

## concepts you need

logits and softmax. a model gives a score (logit) for every possible next token. softmax turns scores into probabilities: `p_i = exp(z_i) / sum_j exp(z_j)`.

cross-entropy. the training loss: `-log p(correct answer)`. minimizing it over many human answers makes the model's probabilities match how often humans gave each answer.

temperature. before softmax, divide the logits by `T`. `T = 1` keeps the learned distribution. `T < 1` makes it sharper (popular answers get more popular). `T -> 0` puts all probability on the top answer, which is the same as greedy decoding (always take the most likely token).

entropy. how spread out a distribution is, in bits: `H = sum_i p_i * log2(1 / p_i)`. a fair pick from 1..n gives the maximum, `log2(n)`. one answer with 100% gives 0.

total variation distance. how different two distributions are: `sum_i |p_i - q_i| / 2`. 0 means the same, 1 means no answer in common. it is the share of picks you would have to move to turn one into the other.

## the experiment: a toy model trained on humans (`main.py`)

data: a survey of about 2200 people (mostly reddit r/SampleSize, 2020) from https://github.com/dannyjameswilliams/randomchoices. it asks for a random number from 1 to 10 and from 1 to 50. there is no 1..30 question in it.

the model, `ToyLLM`, is the last step of an LLM for one fixed prompt: one logit per answer and no input. a real LLM computes its logits from the prompt with a big network. here the prompt never changes, so the logits are the parameters. it is trained with cross-entropy and SGD on the human answers. then `main.py` turns the logits into probabilities at `T = 1.0`, `T = 0.5` and greedy, and compares them with a fair pick and with the humans. it uses the exact probabilities, not samples, so there is no randomness in the output.

the script reads top to bottom in 4 steps: load the human answers, train, compute probabilities, compare. output for 1..50:

```
Pick a number at random between 1 and 50 (2189 people)

            answer    fair  humans   T=1.0   T=0.5  greedy
                37    2.0%    5.8%    5.8%   12.4%  100.0%
                47    2.0%    5.4%    5.4%   10.7%    0.0%
                49    2.0%    5.2%    5.2%    9.6%    0.0%
                27    2.0%    4.6%    4.6%    7.7%    0.0%
                43    2.0%    3.8%    3.8%    5.2%    0.0%
         ends in 7   10.0%   18.9%   18.8%   32.3%  100.0%
     entropy, bits    5.64    5.40    5.40    4.76    0.00
distance to humans   0.238   0.000   0.006   0.219   0.942
```

for 1..10 the top answer is 4: humans 15.0%, `T = 1.0` 15.0%, `T = 0.5` 21.1%, greedy 100%.

what this shows:

- h1: at `T = 1.0` the model matches the humans (distance 0.006 for 1..50, 0.000 for 1..10 at 3 decimals). this is an illustration, not a test: the best solution of cross-entropy for this model is exactly the human frequencies, so it has to learn them.
- h2: lower temperature makes the bias stronger. 37 goes from 5.8% to 12.4% at `T = 0.5` and 100% with greedy. entropy goes down (5.40, 4.76, 0). numbers ending in 7 go from 18.9% (humans, a fair pick gives 10%) to 32.3% at `T = 0.5`.

what this doesn't show: YFarmX (see [sources](#sources)) measured 37 in 45.9% of answers for 1..50 at temperature 1.0. at `T = 1.0` the toy model gives 5.8%, the same as humans. so real chat models are much more biased than a model that only copies humans, and temperature can't explain that. point 2 (instruction tuning) may, but this repo doesn't test it.

## sources

### video

- Veritasium, "Why is this number everywhere?" (2024), https://youtu.be/d6iQrh2TK98. about 37: why people often pick it when asked for a random number, and where else it shows up in math. it is about humans, not LLMs, and about 37, not 17. still useful here: it is the same "most random looking" bias, and our toy model also picks 37 for 1..50.

### humans pick 17

- Cognitive Daily (Dave Munger), "Is 17 the 'most random' number?" (2007), https://scienceblogs.com/cognitivedaily/2007/02/05/is-17-the-most-random-number, and the follow-up "Randomness wrap-up", https://scienceblogs.com/cognitivedaily/2007/02/09/randomness-wrapup. a reader poll, random number from 1 to 20, 347 answers. 17 was the top answer, about 18% (62 of 347), where a fair pick gives 5%. readers had likely seen posts about 17 before, so the sample is biased. range 1..20, not 1..30.

### big LLMs pick 17

- YFarmX, "Why AI keeps picking 17: we tested randomness across 12 models" (2026), https://yfarmx.com/llm-random-numbers-seventeen-bias-research/. 12 models through OpenRouter at temperature 1.0. for 1..30, 17 came in 188 of 235 answers (80.0%). top answers for other ranges: 1..10: 7 (93.3%), 1..20: 14 (28.3%), 1..50: 37 (45.9%), 1..100: 47 (39.4%). 17 was the top answer for 1..30 in all 5 languages tested. a blog post with about 20 tries per model, not a paper. the closest thing to a real measurement I found.
- Huang and Liu, "When every choice is correct: a causal study of numerical preference in language models" (arXiv 2611.06025, 2026), https://arxiv.org/abs/2611.06025. looks inside Qwen3-4B at how it picks a number, with an example where it answers 17. the authors say it does not explain where the preference comes from. I only read the abstract.
- Coronado-Blázquez, "Deterministic or probabilistic? The psychology of LLMs as random number generators" (arXiv 2502.19965, 2025), https://arxiv.org/abs/2502.19965. a paper: LLMs give deterministic, biased answers when asked for a random number, across models, ranges, temperatures and languages. according to EntryPoint AI (below) it never tested a range that contains 17. I only read the abstract.

## how to run

you need [uv](https://docs.astral.sh/uv/). python 3.14 and the packages are installed by uv. torch comes from the CPU-only wheel index (see `pyproject.toml`).

```sh
uv sync
uv run python main.py
```

`main.py` downloads the survey CSV to `data/` if it is missing. it takes a few seconds.

## files

- `main.py`: the experiment, training and analysis in one file.
- `data/random_choices_survey.csv`: survey data (downloaded, not in git). the source repo has no license, so don't publish this file.
