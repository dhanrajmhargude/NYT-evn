"""NYT Connections as a verifiers v1 taskset (multi-turn, chat only)."""

import json
import random
import re
from collections.abc import Iterator
from typing import Literal

import verifiers.v1 as vf
from huggingface_hub import hf_hub_download
from verifiers.v1.harnesses.null.harness import NullHarness

DATASET_ID = "nickting/nyt-connections-datasets-raw"
PUZZLES_FILE = "puzzles/connections.json"
MAX_MISTAKES = 4

SYSTEM_PROMPT = """You are playing NYT Connections.

The puzzle contains 16 words that form exactly 4 groups
of 4 related words.

RULES:

1. Identify one group of 4 related words per turn.
2. You have 4 mistakes allowed before the game ends.
3. Words from correctly identified groups are removed.
4. Only use words currently remaining in the puzzle.
5. You cannot reuse words from previously solved groups.
6. Continue guessing until all 4 groups are identified
   or you run out of mistakes.

RESPONSE FORMAT:

Before each guess, briefly explain why the 4 words
belong together.

Use exactly these tags:

<reason>
Brief explanation of the connection between the words.
</reason>

<guess>
WORD1, WORD2, WORD3, WORD4
</guess>

IMPORTANT:

- Make exactly ONE guess per response.
- Submit exactly FOUR unique words.
- Do not submit multiple groups in one response.
- After receiving feedback, reconsider your next guess
  using the remaining words.
- If you receive "One away" feedback, reconsider
  which word might be incorrect.

Your objective is to identify all four groups
using as few mistakes as possible.
"""

# GAME LOGIC
def plural(n: int) -> str:
    return f"{n} mistake{'s' if n != 1 else ''}"


def play(words: list[str], groups: list[dict], replies: list[str]):
    """Replay the model's replies from the start of the game.

    Returns (found_groups, mistakes, feedback). `feedback` is the message
    to send next, or None when the game is over. Nothing is stored between
    turns, so repeated rollouts of one task cannot share state.
    """
    remaining = list(words)
    found: list[dict] = []
    mistakes = 0
    past_guesses: list[set[str]] = []
    feedback = None

    for reply in replies:
        if len(found) == 4 or mistakes >= MAX_MISTAKES:
            break

        matches = re.findall(r"<guess>(.*?)</guess>", reply, re.DOTALL)
        guess = [
            word.strip().upper()
            for word in re.split(r"[,\n]+", matches[-1] if matches else "")
            if word.strip()
        ]
        guess_set = set(guess)
        error = None
        correct = None

        if not guess:
            error = (
                "No <guess> tags found. "
                "Please provide your answer inside <guess> tags."
            )
        elif len(guess) != 4:
            error = f"Please guess exactly 4 words (you provided {len(guess)})."
        elif len(guess_set) != 4:
            error = "Your guess must contain 4 unique words."
        elif invalid := guess_set - set(remaining):
            error = f"Word(s) not in current puzzle: {', '.join(sorted(invalid))}."
        elif guess_set in past_guesses:
            error = "You already tried these four words."
        else:
            past_guesses.append(guess_set)
            unfound = [g for g in groups if g not in found]
            correct = next(
                (g for g in unfound if set(g["words"]) == guess_set), None
            )
            if correct is None:
                one_away = any(
                    len(guess_set & set(g["words"])) == 3 for g in unfound
                )
                error = "Incorrect. One away!" if one_away else "Incorrect."

        if correct:
            found.append(correct)
            remaining = [w for w in remaining if w not in guess_set]
            feedback = (
                f"Correct! {correct['name']}\n\n"
                f"Remaining words ({len(remaining)}): {', '.join(remaining)}\n\n"
                "Make your next guess."
            )
        else:
            mistakes += 1
            guess_line = f"Your incorrect guess: {', '.join(guess)}\n" if guess else ""
            feedback = (
                f"{guess_line}{error} "
                f"{plural(MAX_MISTAKES - mistakes)} remaining.\n\n"
                f"Current words ({len(remaining)}): {', '.join(remaining)}"
            )

    if len(found) == 4 or mistakes >= MAX_MISTAKES:
        feedback = None

    return found, mistakes, feedback

# TASK
class ConnectionsData(vf.TaskData):
    words: list[str]
    groups: list[dict]
    date: str


class ConnectionsTask(vf.Task[ConnectionsData, vf.State, vf.TaskConfig]):

    def _play(self, trace: vf.Trace):
        replies = [m.content or "" for m in trace.assistant_messages]
        return play(self.data.words, self.data.groups, replies)

    async def nudge(self, trace: vf.Trace, runtime: vf.Runtime) -> str | None:
        """Send feedback and ask for another turn; None ends the game."""
        return self._play(trace)[2]

    @vf.reward
    async def connections_reward(self, trace: vf.Trace) -> float:
        found, mistakes, _ = self._play(trace)
        score = sum((g["level"] + 1) / 10 for g in found)
        return max(0.0, score - 0.1 * mistakes)

    @vf.metric
    async def game_metrics(self, trace: vf.Trace) -> dict[str, float]:
        found, mistakes, _ = self._play(trace)
        levels = {g["level"] for g in found}
        return {
            "groups_found": float(len(found)),
            "mistakes_used": float(mistakes),
            "solved": float(len(found) == 4),
            **{f"solved_level_{n}": float(n in levels) for n in range(4)},
        }
# TASKSET

class ConnectionsConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "eval"
    """Eval is the newest 10% of puzzles; train is the rest."""
    seed: int = 42
    train_shuffles: int = 4
    revision: str = "main"
    """Dataset commit hash. Pin it for reproducible results."""


def read_puzzle(puzzle: dict) -> tuple[list[str], list[dict]]:
    groups = [
        {
            "name": answer["group"],
            "level": int(answer["level"]),
            "words": [word.strip().upper() for word in answer["members"]],
        }
        for answer in puzzle["answers"]
    ]
    words = [word for group in groups for word in group["words"]]

    if len(groups) != 4 or any(len(g["words"]) != 4 for g in groups):
        raise ValueError(f"Invalid puzzle structure: {puzzle['id']}")
    if any(not word for word in words):
        raise ValueError(f"Empty words found in puzzle: {puzzle['id']}")
    if len(set(words)) != 16:
        raise ValueError(f"Duplicate words in puzzle: {puzzle['id']}")

    return words, groups


class ConnectionsTaskset(vf.Taskset[ConnectionsTask, ConnectionsConfig]):

    def load(self) -> Iterator[ConnectionsTask]:
        path = hf_hub_download(
            repo_id=DATASET_ID,
            filename=PUZZLES_FILE,
            repo_type="dataset",
            revision=self.config.revision,
        )
        with open(path, encoding="utf-8") as f:
            puzzles = sorted(json.load(f), key=lambda p: p["date"])

        cut = int(len(puzzles) * 0.9)
        rng = random.Random(self.config.seed)

        def tasks(selected, shuffles):
            for puzzle in selected:
                words, groups = read_puzzle(puzzle)
                for i in range(shuffles):
                    shuffled = list(words)
                    rng.shuffle(shuffled)
                    yield ConnectionsTask(
                        ConnectionsData(
                            id=f"{puzzle['id']}-{i}",
                            prompt=(
                                f"The 16 words are:\n{', '.join(shuffled)}\n\n"
                                "Find the 4 groups of 4 related words. "
                                "Make your first guess."
                            ),
                            system_prompt=SYSTEM_PROMPT,
                            words=shuffled,
                            groups=groups,
                            date=puzzle["date"],
                        ),
                        self.config.task,
                    )

        # Eval is always shuffled first, so train settings never change it.
        eval_tasks = list(tasks(puzzles[cut:], 1))
        if self.config.split == "eval":
            yield from eval_tasks
        else:
            yield from tasks(puzzles[:cut], self.config.train_shuffles)

class ConnectionsHarness(NullHarness):
    """Plain chat with no tools. Bundling it makes it this taskset's default."""
__all__ = ["ConnectionsTaskset", "ConnectionsHarness"]