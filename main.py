import csv
import math
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


DATA_URL = "https://raw.githubusercontent.com/dannyjameswilliams/randomchoices/main/data/survey.csv"
DATA_PATH = Path(__file__).parent / "data" / "random_choices_survey.csv"
QUESTIONS = {
    10: "Pick a number at random between 1 and 10",
    50: "Pick a number at random between 1 and 50",
}
TOP = 5


class ToyLLM(nn.Module):
    """The last step of an LLM for one fixed prompt: one logit per answer, no input."""

    def __init__(self, size):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(size))

    def forward(self, batch_size):
        return self.logits.expand(batch_size, -1)


if not DATA_PATH.exists():
    DATA_PATH.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
with open(DATA_PATH, newline="") as file:
    rows = list(csv.DictReader(file))


for size, question in QUESTIONS.items():
    # 1. human answers, as class indices 0..size-1
    answers = torch.tensor(
        [int(row[question]) - 1 for row in rows if row[question].strip().isdigit()]
    )

    # 2. train the model on them with cross-entropy
    model = ToyLLM(size)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(500):
        loss = F.cross_entropy(model(len(answers)), answers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 3. answer probabilities: fair pick, humans, and the model at lower temperatures
    logits = model(1)[0].detach()
    columns = {
        "fair": torch.full((size,), 1 / size),
        "humans": torch.bincount(answers, minlength=size) / len(answers),
        "T=1.0": F.softmax(logits / 1.0, dim=0),
        "T=0.5": F.softmax(logits / 0.5, dim=0),
        "greedy": F.one_hot(logits.argmax(), size).float(),
    }
    humans = columns["humans"]

    # 4. compare them
    print(f"\n{question} ({len(answers)} people)\n")
    print(f"{'answer':>18}" + "".join(f"{name:>8}" for name in columns))
    for i in humans.argsort(descending=True)[:TOP]:
        print(f"{i + 1:18d}" + "".join(f"{p[i]:8.1%}" for p in columns.values()))

    probs = columns.values()
    stats = {
        "ends in 7": [f"{p[6::10].sum():.1%}" for p in probs],
        "entropy, bits": [
            f"{torch.special.entr(p).sum() / math.log(2):.2f}" for p in probs
        ],
        "distance to humans": [f"{(p - humans).abs().sum() / 2:.3f}" for p in probs],
    }

    for name, values in stats.items():
        print(f"{name:>18}" + "".join(f"{v:>8}" for v in values))
    print()
