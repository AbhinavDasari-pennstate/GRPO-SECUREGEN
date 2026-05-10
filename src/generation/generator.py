"""
K-rollout code generation.

Generates K independent code completions for a single prompt using
temperature-controlled sampling. All K samples are generated in one
batched forward pass where possible to maximise GPU utilisation.
"""
import torch
from typing import List, Optional


def _build_byte_decoder():
    """Return the GPT-2 unicode→byte reverse map."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for c, b in zip(cs, bs)}


_BYTE_DECODER = _build_byte_decoder()


def _fix_bpe_decode(text: str) -> str:
    """Convert GPT-2 byte-level BPE unicode back to a proper UTF-8 string.

    deepseek-coder uses a GPT-2 style byte-level BPE vocabulary but is loaded
    as LlamaTokenizer, whose decode() does not apply the byte→unicode reverse
    mapping.  Characters like Ġ (U+0120) and Ċ (U+010A) are the BPE-encoded
    forms of space (0x20) and newline (0x0A) respectively.
    """
    # Fast path: skip conversion if the text only contains plain ASCII
    if all(ord(c) < 128 for c in text):
        return text
    byte_list = []
    for char in text:
        b = _BYTE_DECODER.get(char)
        if b is not None:
            byte_list.append(b)
        else:
            byte_list.extend(char.encode("utf-8", errors="replace"))
    return bytes(byte_list).decode("utf-8", errors="replace")


def _wrap_generation_prompt(user_prompt: str) -> str:
    """
    Prepend generation instructions that steer the model toward plain,
    compilable C output — no markdown fences, no prose preamble, headers
    included, stub main provided when only a function is requested.
    """
    return (
        "Output only valid C code.\n"
        "Do not use markdown fences.\n"
        "Do not include any explanation or comments outside the code.\n"
        "Return a single self-contained C source file.\n"
        "Include all required standard headers.\n"
        "If the task asks for only a function, still provide a minimal "
        "compilable file with that function and a stub main() that returns 0.\n\n"
        f"Task:\n{user_prompt}\n"
    )


def generate_k_rollouts(
    model,
    tokenizer,
    prompt: str,
    K: int = 8,
    temperature: float = 0.8,
    max_new_tokens: int = 1024,
    top_p: float = 0.95,
    device: Optional[torch.device] = None,
) -> List[str]:
    """
    Generate K independent rollouts for a single prompt.

    Args:
        model: HuggingFace CausalLM (may be PEFT-wrapped)
        tokenizer: Corresponding tokenizer
        prompt: The C programming task prompt
        K: Number of independent rollouts
        temperature: Sampling temperature (higher = more diverse)
        max_new_tokens: Max tokens to generate per rollout
        top_p: Nucleus sampling threshold
        device: Torch device (inferred from model if None)

    Returns:
        List of K raw string outputs (not yet cleaned)
    """
    if device is None:
        device = next(model.parameters()).device

    wrapped = _wrap_generation_prompt(prompt)
    if tokenizer.chat_template is not None:
        messages = [{"role": "user", "content": wrapped}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        formatted = wrapped

    inputs = tokenizer(
        formatted,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(device)

    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=K,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (strip the prompt)
    rollouts = []
    for i in range(K):
        new_tokens = outputs[i][input_len:]
        text = _fix_bpe_decode(tokenizer.decode(new_tokens, skip_special_tokens=True))
        rollouts.append(text)

    return rollouts


def get_token_ids(
    tokenizer,
    text: str,
    device: torch.device,
    max_length: int = 1024,
) -> List[int]:
    """Encode text and return token IDs as a plain Python list."""
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    return enc["input_ids"][0].tolist()


def compute_log_probs(
    model,
    tokenizer,
    prompt: str,
    completion: str,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute per-token log-probabilities of a completion given a prompt.

    Used for the KL-penalty term and for GRPO's importance-sampling ratio.

    Returns:
        Tensor of shape (completion_len,) — one log-prob per generated token.
    """
    # Guard: empty completion produces an empty tensor whose .mean() is NaN
    if not completion.strip():
        return torch.zeros(1, device=device, requires_grad=True)

    wrapped = _wrap_generation_prompt(prompt)
    if tokenizer.chat_template is not None:
        messages = [{"role": "user", "content": wrapped}]
        formatted_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        formatted_prompt = wrapped

    full_text = formatted_prompt + completion
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    prompt_enc = tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
    prompt_len = prompt_enc["input_ids"].shape[1]

    out = model(**enc, labels=enc["input_ids"])

    # Shift logits/labels to align with next-token prediction
    logits = out.logits[0, prompt_len - 1 : -1, :]  # (completion_len, vocab)
    labels = enc["input_ids"][0, prompt_len:]         # (completion_len,)

    if len(labels) == 0:
        return torch.zeros(1, device=device, requires_grad=True)

    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs[range(len(labels)), labels]
    return token_log_probs
