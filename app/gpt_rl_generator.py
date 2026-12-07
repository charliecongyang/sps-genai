"""Run the frozen Assignment 5 GPT on a CPU, using the notebook's sampler."""

from pathlib import Path

import torch

from app.gpt_model import GPT


WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "monte_cristo_gpt_rl.pt"
MAX_NEW_TOKENS = 12


class RLTextGenerator:
    def __init__(self, weights: Path = WEIGHTS):
        data = torch.load(weights, map_location="cpu", weights_only=True)
        self.vocab = data["vocab"]
        self.word_by_id = {idx: word for word, idx in self.vocab.items()}
        self.context_len = data["config"]["max_len"]
        self.model = GPT(**data["config"]).cpu()
        self.model.load_state_dict(data["model_state_dict"], strict=True)
        self.model.eval()

    @torch.inference_mode()
    def sample(self, prompt_words: list[str], seed: int) -> list[str]:
        rng = torch.Generator(device="cpu").manual_seed(seed)
        ids = [self.vocab.get(w, self.vocab["<UNK>"]) for w in prompt_words]
        reply = []
        for _ in range(MAX_NEW_TOKENS):
            x = torch.tensor([ids[-self.context_len:]], dtype=torch.long, device="cpu")
            logits, _ = self.model(x)
            scores = logits[0, -1].clone()
            scores[:2] = -torch.inf  # PAD and UNK, as in the baseline and held-out test.
            token = torch.multinomial(scores.softmax(-1), 1, generator=rng).item()
            ids.append(token)
            reply.append(self.word_by_id[token])
            if token == self.vocab["end"]:
                break
        return reply
