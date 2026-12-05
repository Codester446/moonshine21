# Moonshine21
### The Distilled Blackjack Neural Network
***Developed by Cody Baker (Codester446)***

Moonshine21 is a small neural network, built from scratch in PyTorch, that tells you the best move for any blackjack hand: **Hit, Stand, Double or Split**.

The project compares two ways of training the same network:
- **Traditional training:** the network learns straight from a basic strategy chart.
- **Distillation:** a teacher LLM (Qwen3:14b in testing, about 12 GB) answers every blackjack situation, and the network learns from those answers instead.

The [results](#results) for the project are included in this README (along with a sneak peek into the future of Moonshine21).

Both use the same [table rules](#table-rules), the same [network](#neural-network-architecture) and the same [weights file format](#weights-file-format) so that the player program can load either one.

This is more of an experiment than an attempt to build an efficient or perfect model.

---

## Important Disclosure
**Only distill from models whose license allows it.** Most closed-weight model providers (for example, the big commercial chat APIs) forbid using their outputs to train other models in their terms of service. You are responsible for checking the license of any teacher model you use with this code. The default teacher, Qwen3:14b, is open-weight under the Apache 2.0 license. If you aren't sure about another model, stick with the default.

---

## Quick Start
**Requirements:**
- Python 3 (developed on Python 3.14)
- PyTorch (developed on PyTorch 2.14)
- The OpenAI client library (Ollama accepts the same request format as OpenAI)
- Ollama (developed on version 0.40.21) with Qwen3:14b, or another model served through an OpenAI-compatible API

Ollama and the OpenAI library are only needed for distillation. Traditional training only needs PyTorch. **The player (`moonshine21.py`) needs nothing beyond Python itself.**

```bash
pip install torch
pip install openai

# Install Ollama (Windows PowerShell; see ollama.com for macOS and Linux)
irm https://ollama.com/install.ps1 | iex
ollama pull qwen3:14b
```

**Play:**

There are two ways to play:
1. Download the app: go to the [Releases](https://github.com/Codester446/moonshine21/releases) page and download the zip for your system. Nothing else needs to be installed.
   - **Windows:** unzip it and run `Moonshine21.exe` inside the `Moonshine21` folder.
   - **macOS (Apple Silicon):** unzip it and open `Moonshine21` inside the `Moonshine21` folder. If your Mac blocks it, go to System Settings -> Privacy & Security, scroll down and click **Open Anyway** next to Moonshine21. Because the app isn't signed by Apple, macOS may say it is "damaged", fail to load Python, or open it as text. In that case you must build the application yourself.
   - **Linux:** there is no prebuilt app, so use option 2 or build it yourself (see below).

2. Running the program yourself: ```python moonshine21.py```

**No matter the method you use to launch**, when asked, type the name of a weights file, such as `m21_distilled_weights.txt` or `m21_weights.txt`. If the file isn't found as typed, the program looks for it in `data/`.

## How to Play

Type your cards, then the dealer's face-up card **last**, separated by spaces:

```
<your card> <your card> [<more cards> ...] <dealer's card>
```

- Number cards are their value (2–10).
- **J, Q and K are 10.**
- **Aces are 11.** The program works out when an ace has to count as 1.
- Type `quit` to exit.


### Splitting
When the network says **SPLIT**, play each new hand separately by entering it as its own hand:
```
--> 8 8 10     → SPLIT
--> 8 3 10     → first hand after the split
--> 8 10 10    → second hand after the split
```
Doubling after a split is allowed under these table rules, so a split hand can come back as DOUBLE, and you can really do it.

---

## DIY

**Train the network (Optional).** Each trainer writes its weights file into the `data/` folder:
```bash
# Distillation (asking the teacher LLM can take a while)
# Writes data/teacher_answers.json and data/m21_distilled_weights.txt
python m21_train.py

# Traditional training from the basic strategy chart (fast, a few seconds)
# Writes data/m21_weights.txt
python m21_train_basic.py
```
When downloading the codebase, it comes with pretrained weights/biases and answers from Qwen as the teacher LLM. You do not need to train the network yourself. The files are already located under the ```data/``` folder. **Retraining will override the provided weights/LLM answers**, so rename the output files before running the training yourself.

**Create the .exe/.app:**

The repo includes `Moonshine21.spec`, so the shortest way is:
```bash
python -m PyInstaller Moonshine21.spec --noconfirm --clean
```
Or without the spec file:
```bash
# Windows
python -m PyInstaller --onedir --noconfirm --name Moonshine21 --add-data "data:data" moonshine21.py

# Mac
python3 -m PyInstaller --onedir --noconfirm --name Moonshine21 --add-data "data:data" moonshine21.py
# You may need to go to System Settings -> Privacy & Security, then scroll down and click Open Anyway next to Moonshine21 if you Mac blocks the program
```

---

## How It Works

Example: you hold A, 6, 10 and the dealer shows a 9.

```
  Your cards       11 6 10 9
       |
       |   transform_to_cards()
       v
  Situation        ("hard", 17, 9)
       |
       |   encode_question()
       v
  30 inputs        slots 13 and 27 are 1, the rest are 0
       |
       |   forward_propagation()
       v
  4 scores         HIT 0.02   STAND 0.98   DOUBLE 0.00   SPLIT 0.00
       |
       |   argmax + table rules
       v
  Move             STAND
```

1. **Cards → situation.** The player's cards become a *kind* (`hard`, `soft` or `pair`), a *value* and the dealer's card. Aces start at 11 and drop to 1 one at a time while the hand is over 21.
2. **Situation → 30 inputs.** The situation is encoded as on/off flags (see below).
3. **Network → 4 scores.** Two hidden layers turn the 30 flags into a score for each action.
4. **Scores → move.** The highest score wins (`argmax`), then the table rules are applied (no doubling after hitting).

The network never sees individual cards, only the total, soft, pair and dealer. So it handles hands of any length: `5 3 8` is the same hard 16 as `10 6`.

---

## Distillation

Distillation means training a small "student" model to copy a larger "teacher" model's answers. Here the student is Moonshine21's 836-number network and the teacher is an LLM running in Ollama.

```
  380 situations          ("hard", 16, 10), ("pair", 8, 6), ...
       |
       |   build_message()   one question per situation
       v
  Teacher LLM             "STAND"
       |
       |   question_teacher()   clean up the reply, map it to a code
       v
  teacher_answers.json    {"hard,16,10": "S", ...}
       |
       |   build_truth_table()
       v
  Training                same network, same settings as traditional training
       |
       v
  m21_distilled_weights.txt
```

### Asking the teacher
When `m21_train.py` starts, it asks whether to gather new data from the teacher. Answer `Y` to ask the LLM again, or anything else to train on the existing `data/teacher_answers.json`.

Each question is sent as two messages:
- **System message** (the same every time): the LLM is a basic strategy expert, the table rules, and "answer with exactly one word: HIT, STAND, DOUBLE, or SPLIT."
- **User message** (one per situation), for example: *"You currently have a hard 16. The dealer shows 10. Your options are HIT, STAND, or DOUBLE. What is the correct play?"* SPLIT is only offered when the hand is a pair.

The reply is trimmed and upper-cased. If it isn't exactly one of the four words, the question is asked again, up to `MAX_TRIES` (3) times. A situation that never gets a usable answer is skipped, reported in the console and left out of training.

The answers file is rewritten after every answer, so if the run is stopped partway, the answers gathered so far are kept. Starting a new gathering run begins again from an empty file.

### Training on the answers
Training then works exactly like traditional training (see the next sections), with the teacher's answers in place of the chart. The network is trained until it matches **the teacher** on every situation it has an answer for. The accuracy printed at the end is measured against the teacher's answers, not the basic strategy chart, so if the teacher gets a hand wrong, the network learns that mistake too. That is the point of the comparison: the distilled network can only be as good as its teacher.

### Changing the teacher
All teacher settings in `teacher.py`:

| Setting | Default | Meaning |
|---|---|---|
| `TEACHER_MODEL` | `qwen3:14b` | Model name, as Ollama (or your server) knows it |
| `TEACHER_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint |
| `API_KEY` | `ollama` | Ollama ignores this, but the client library needs a value |
| `MAX_TRIES` | `3` | Attempts per situation before skipping it |

Any server with an OpenAI-compatible chat API works. Check the model's license first (see the disclosure above).

---

## Results

After training Moonshine21 on both Qwen3:14b and basic strategy, the results were probably what you expected. Moonshine21 is a better fit using basic strategy as a training guide than Qwen3:14b and significantly faster. Prompting takes 1.5 hours and training Moonshine21 for the full 1,000 epochs to reach roughly 95% accuracy or higher (compared to Qwen), whereas it only takes on average 44 epochs to train Moonshine21 to 100% accuracy (compared to basic strategy). Qwen is not always right with its answers, and therefore the 95% accuracy can be misleading. Distilling from another model is better suited for training models on answers where there is more than one right answer.

**Moonshine21 is ultimately intended to play blackjack while counting cards**, which is where distilling the solution from another model could be useful. At this time it only plays basic strategy.

*PC Specs*: Lenovo Legion Pro 7 (Intel Ultra 9 275HX CPU, 32GB DDR5 RAM, NVIDIA GeForce RTX 5070Ti Laptop GPU)

---

## Neural Network Architecture

```
 30 inputs  ──▶  16 hidden  ──▶  16 hidden  ──▶  4 outputs
             w1 (30×16)     w2 (16×16)      w3 (16×4)
             + b1 (16)      + b2 (16)       + b3 (4)
             sigmoid        sigmoid         sigmoid
```

**Parameters:** 480 + 256 + 64 weights and 16 + 16 + 4 biases = **836 numbers** in total.

### Inputs (30)

| Slots | Meaning | Encoding |
|---|---|---|
| 0–17 | Player total, 4–21 (slot = total − 4) | **one-hot**: exactly one is 1 |
| 18 | Soft: an ace is counting as 11 | binary flag |
| 19 | Pair: the first two cards match (can split) | binary flag |
| 20–29 | Dealer's card, 2–11 (slot = 20 + card − 2) | **one-hot**: exactly one is 1 |

The player total and the dealer's card each use **one-hot encoding**: every possible value has its own input, and exactly one input in the group is 1 while the rest are 0. That way the network doesn't treat totals as amounts on a scale. Hard 16 isn't "a bit more than hard 15", it's a completely different decision. Soft and pair are separate yes/no flags that can be on at the same time: a pair of aces is encoded as a soft 12 with the pair flag on.

### Outputs (4)

| Output | Action |
|---|---|
| 0 | Hit |
| 1 | Stand |
| 2 | Double (covers both `D` and `Ds` from the chart) |
| 3 | Split |

---

## Training

Both trainers use the same settings. Only the source of the correct answers differs.

| Setting | Value |
|---|---|
| Situations | Every row in the chart: 18 hard + 10 soft + 10 pair rows × 10 dealer cards = **380** |
| Correct answers | Traditional: the basic strategy chart. Distillation: the teacher LLM's answers (any skipped situations are left out). |
| Targets | One-hot, e.g. Stand = `[0, 1, 0, 0]` |
| Loss | ½ × squared error, summed over the 4 outputs |
| Gradients | PyTorch autograd (`loss.backward()`) |
| Update | Plain gradient descent, one situation at a time, learning rate 0.5 |
| Starting weights | Random, uniform in [−1, 1] |
| Stopping rule | Stop as soon as the network picks the right move for **every** training situation (max 1,000 epochs) |

**Why stop on accuracy instead of error?** The network's pick is whichever output is highest, so it can be 100% right while the outputs are still well short of exactly 0 and 1. In testing, an error threshold carried over from an earlier OR/XOR project stopped training after only a few epochs, with the network still getting a large share of the chart wrong. Counting correct answers is the honest measure of done.

### Output files

All generated files are saved in the `data/` folder next to the scripts. The folder is created automatically if it doesn't exist.

| File | Written by | Contents |
|---|---|---|
| `teacher_answers.json` | `m21_train.py` | The teacher's answer for each situation, e.g. `"hard,16,10": "S"` |
| `m21_distilled_weights.txt` | `m21_train.py` | Weights and biases trained on the teacher's answers |
| `m21_weights.txt` | `m21_train_basic.py` | Weights and biases trained on the basic strategy chart |

### Weights file format
Both weight files are plain text: six lines, one per tensor, each tensor flattened row by row with 9 significant digits.

| Line | Tensor | Values |
|---|---|---|
| 1 | w1 | 480 |
| 2 | w2 | 256 |
| 3 | w3 | 64 |
| 4 | b1 | 16 |
| 5 | b2 | 16 |
| 6 | b3 | 4 |

`moonshine21.py` checks that the file holds exactly 836 numbers, then slices them back into the weights and biases as plain Python lists, in the same order.

---

## Table Rules

- 4 to 8 decks
- Dealer **stands on soft 17**
- Player may double on any first two cards
- Player may **double after splitting**
- No surrender

These are common casino rules. The basic strategy chart in `basic_strategy.py` is written for them, and the same text is sent to the teacher LLM, so both trainers learn the same game.

---

## Design Decisions & Limitations

### `D` and `Ds` are both "Double"
The chart has two kinds of double:
- **D**: double if allowed, otherwise **hit**
- **Ds**: double if allowed, otherwise **stand**

The network has one Double output, so it learns *"double here"* but not what to do if doubling isn't allowed. The teacher LLM only ever answers "DOUBLE", so distillation has the same limit.

### Double fallback
You can only double on your first two cards. If you have 3 or more cards and the network says DOUBLE, the program applies the chart's fallback as a rule:
- **soft 18 → STAND** (the only place `Ds` appears in this chart)
- **anything else → HIT**

**Why not use the network's second-highest score?** The one-hot targets only ever teach the network what's *right*, so it never learns what comes second.

A future version could teach this directly with a 31st input, "can double", training each situation both with and without doubling allowed.

### Not covered
- **Surrender** and **insurance** aren't modeled.
- **Split aces** usually only get one more card each at a casino. That's up to the player.
- **Re-splitting** works by entering the new hand again, if your casino allows it.
- The network gives **basic strategy**. It doesn't count cards or adjust for what's left in the shoe.

---

## Project Files

| File | What it does |
|---|---|
| `basic_strategy.py` | The basic strategy chart (hard, soft and pair tables), `lookup()`, the dealer upcards and the table rules text. The answer key for traditional training. |
| `m21_train_basic.py` | Traditional training. Builds the 380-situation table from the chart, defines the network, trains it and saves `data/m21_weights.txt`. |
| `teacher.py` | Teacher LLM settings (model, server address, API key, retries), the connection to the server and the `data/` folder location. |
| `m21_train.py` | Distillation. Asks the teacher LLM every situation, saves the answers to `data/teacher_answers.json`, trains the network on them and saves `data/m21_distilled_weights.txt`. |
| `moonshine21.py` | The interactive player. It has its own copy of the encoding and forward pass written in plain Python, so it doesn't need PyTorch and the built app stays small. **If you change the encoding or network shape in `m21_train_basic.py`, change it here too.** It can load either weights file. |
| `data/` | Generated files: the teacher's answers and both weight files. |

---

## Glossary

In case you are not familiar with some of the terms in the README, here is a provided glossary.

| Term | Meaning |
|---|---|
| **Hard hand** | No ace, or every ace has to count as 1. Example: 10 + 6 = hard 16. |
| **Soft hand** | An ace is counting as 11, so one more card can't bust you. Example: A + 6 = soft 17. |
| **Pair** | First two cards of the same value, which can be split into two hands. |
| **Upcard** | The dealer's face-up card. |
| **Double** | Double your bet, take exactly one more card, then stand. First two cards only. |
| **Split** | Turn a pair into two separate hands, each with its own bet. |
| **One-hot** | A group of inputs where exactly one is 1 and the rest are 0. |
| **Epoch** | One pass through all the training situations. |
| **Distillation** | Training a small "student" model to copy a large "teacher" model's answers. |
| **Teacher** | The large model whose answers are copied. Here, an LLM running in Ollama. |
| **Student** | The small model being trained. Here, Moonshine21's network. |
| **Open-weight** | A model whose trained weights are published for anyone to download and run. |
