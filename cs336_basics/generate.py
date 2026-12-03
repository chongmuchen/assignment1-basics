"""Generate text from a training run and its byte-level BPE tokenizer."""

import argparse
import json
from pathlib import Path

import torch

from .attention import softmax
from .tokenizer import Tokenizer
from .transformer import TransformerLM


def sample_token(logits, temperature, top_p):
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("expected temperature >= 0 and 0 < top_p <= 1")
    if temperature == 0:
        return logits.argmax().item()
    probabilities = softmax((logits.float() - logits.max()) / temperature, dim=-1)
    if top_p == 1:
        return torch.multinomial(probabilities, 1).item()
    probs, indices = probabilities.sort(descending=True)
    # Include the token whose probability first reaches or crosses top_p.
    keep = torch.empty_like(probs, dtype=torch.bool)
    keep[0] = True
    keep[1:] = probs.cumsum(dim=0)[:-1] < top_p
    selected = torch.multinomial(probs.masked_fill(~keep, 0), 1)
    return indices[selected].item()


@torch.inference_mode()
def generate_ids(model, prompt_ids, eos_id, max_new_tokens=256, temperature=1.0, top_p=1.0):
    """Return the continuation, including the first generated EOS when present."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    history = list(prompt_ids) or [eos_id]
    continuation = []
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            inputs = torch.tensor([history[-model.context_length :]], device=device, dtype=torch.long)
            token = sample_token(model(inputs)[0, -1], temperature, top_p)
            history.append(token)
            continuation.append(token)
            if token == eos_id:
                break
    finally:
        model.train(was_training)
    return continuation


def generate_text(
    run_dir, tokenizer_dir, prompt, *, max_new_tokens=256, temperature=0.8, top_p=0.9, device="cpu", seed=42
):
    torch.manual_seed(seed)
    run_dir, tokenizer_dir = Path(run_dir), Path(tokenizer_dir)
    config = json.loads((run_dir / "config.json").read_text())["model"]
    model = TransformerLM(**config, device=device)
    weights = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model"])
    tokenizer = Tokenizer.from_files(tokenizer_dir / "vocab.json", tokenizer_dir / "merges.json", ["<|endoftext|>"])
    (eos_id,) = tokenizer.encode("<|endoftext|>")
    ids = generate_ids(model, tokenizer.encode(prompt), eos_id, max_new_tokens, temperature, top_p)
    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("tokenizer_dir", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(args.prompt + generate_text(**vars(args)))


if __name__ == "__main__":
    main()
