# NYT Connections RL Environment

## Overview

- **Environment name:** NYT Connections
- **Environment ID:** dhanraj/Nyt-connection 
- **Task type:** Multi-turn, reasoning, word-puzzle
- **Description:** Recreate the NYT Connections game. The model receives 16 shuffled words and must identify the four hidden groups of four related words.
- **Output format:** One guess per turn, wrapped in `<guess>` tags, with reasoning in `<reason>` tags.
- **Maximum turns:** 16

## Dataset

- **Primary dataset:** [`nickting/nyt-connections-datasets-raw`](https://huggingface.co/datasets/nickting/nyt-connections-datasets-raw)
- **Dataset file:** `puzzles/connections.json`
- **Total puzzles:** 831
- **Split strategy:** Chronological 90/10 split after sorting puzzles by date.
- **Training split:** 747 puzzles (approximately 90%)
- **Evaluation split:** 84 puzzles (approximately 10%)

The newest puzzles are reserved for evaluation. They are held out and must not be used during RL training.

### Dataset split

| Split | Puzzles | Purpose |
|---|---:|---|
| Train | 747 | RL training |
| Eval | 84 | Held-out evaluation |
| **Total** | **831** | |

### Shuffling

- Evaluation uses one shuffled version per puzzle to keep benchmark comparisons consistent.
- Training can generate multiple shuffled versions per puzzle using the configured `train_shuffles` setting.
- A seed is used to make shuffling reproducible.

## Task

The model must find four groups of four related words from the 16 words shown.

Each group is assigned a difficulty level in the source dataset:

| Dataset level | NYT colour | Difficulty |
|---:|---|---|
| 0 | Yellow | Easiest |
| 1 | Green | Second easiest |
| 2 | Blue | Second hardest |
| 3 | Purple | Hardest |

These difficulty labels come from the puzzle data; they are not newly assigned by the environment.

### Response format

The model should provide brief reasoning followed by exactly one four-word guess:

```xml
<reason>
Briefly explain the relationship between the four proposed words.
</reason>
<guess>
WORD1, WORD2, WORD3, WORD4
</guess>
```

Only one group should be guessed per turn.

## Game Rules

- Each puzzle contains 16 words divided into exactly four groups.
- Each group contains exactly four words.
- A guess must contain four unique words that are currently remaining.
- A correct guess removes those four words from the board.
- The environment allows a maximum of four mistakes.
- A guess matching three words from an undiscovered group receives **One away!** feedback.
- Repeating a previously submitted guess is treated as a mistake in this environment.
- The game ends when all four groups are found, the player reaches four mistakes, or the 16-turn limit is reached.

### Environment feedback

The environment can return feedback such as:

- **Correct guess:** `Correct! [Category]`, followed by the remaining words.
- **Incorrect guess:** An incorrect-guess message and the number of mistakes remaining.
- **One away:** `Incorrect. One away!` when exactly three guessed words belong to the same undiscovered group.
- **Invalid guess:** Feedback when the response is missing a valid `<guess>` tag, contains the wrong number of words, includes duplicates, or uses words that are no longer available.
- **Win:** The interaction terminates when all four groups have been found.
- **Loss:** The interaction terminates when four mistakes have been used or the maximum turn limit is reached.

## Reward Function

The environment uses a difficulty-weighted reward based on the groups correctly found, with a penalty for mistakes.

\[
R = \max\left(0,\ \sum_{g \in G_{\text{found}}}\frac{\text{level}(g)+1}{10} - 0.1 \times \text{mistakes}\right)
\]

Where:

- \(G_{\text{found}}\) is the set of groups correctly identified.
- `level(g)` is the difficulty level stored in the dataset: Yellow = 0, Green = 1, Blue = 2, Purple = 3.
- Each mistake subtracts 0.1 from the score.
- The maximum possible reward is 1.0, achieved by finding all four groups without mistakes.
- The reward is floored at 0.0.

### Group reward weights

| Dataset level | NYT colour | Reward for finding the group |
|---:|---|---:|
| 0 | Yellow | 0.1 |
| 1 | Green | 0.2 |
| 2 | Blue | 0.3 |
| 3 | Purple | 0.4 |

### Reward examples

| Outcome | Calculation | Reward |
|---|---|---:|
| All four groups, no mistakes | 0.1 + 0.2 + 0.3 + 0.4 | 1.0 |
| All four groups, one mistake | 1.0 − 0.1 | 0.9 |
| All four groups, three mistakes | 1.0 − 0.3 | 0.7 |
| Yellow, Green and Blue found, one mistake | 0.1 + 0.2 + 0.3 − 0.1 | 0.5 |

## Metrics

The environment tracks:

| Metric | Meaning |
|---|---|
| `groups_found` | Number of groups correctly identified (0–4) |
| `mistakes_used` | Number of mistakes made (0–4) |
| `solved` | Whether all four groups were found |
| `solved_level_0` | Whether the Yellow group was found |
| `solved_level_1` | Whether the Green group was found |
| `solved_level_2` | Whether the Blue group was found |
| `solved_level_3` | Whether the Purple group was found |

For benchmark analysis, report solve rate, average reward, average mistakes, average turns, and per-level solve rates.

## Evaluation Protocol

1. Evaluate the base model on the held-out 84-puzzle evaluation split before RL training.
2. Keep the evaluation puzzles out of the training data.
3. Train the model using the 747-puzzle training split.
4. Evaluate the trained model on the same 84 held-out puzzles.
5. Compare the base and trained models using the same model settings, prompt, environment rules, and evaluation shuffles.

## Preliminary Test

Only **3 evaluation puzzles** (2025-09-15 to 2025-09-17) were tested using a custom Google Colab script rather than the packaged environment. This sample is too small to measure overall model performance.

| Model | Puzzles | Avg reward | Solved | Avg groups | Avg mistakes |
|---|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite` | 3 | 0.77 | 2 of 3 | 3.7 / 4 | 1.7 |

These results are preliminary and should be treated only as an initial functionality check, not as the final evaluation baseline. A full evaluation on all 84 held-out puzzles is still needed.
