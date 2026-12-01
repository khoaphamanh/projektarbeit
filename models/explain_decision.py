"""Ask the fine-tuned model to explain one of its predictions."""

from pathlib import Path

import torch
from peft import PeftModel

from data.preprocessing import DataPreprocessing

from .llm import LLM

# One test instance per dataset, both with true label Y = 1
SAMPLE_QUESTIONS = {
    "HST": (
        "Tell me if the value of Y is 0 or 1. If the features are: 0.0000, 0.0000, 1.0000, "
        "0.0000, 0.0000, 0.0000, 0.0000, 0.5000, 0.5254, 0.5163, 0.5137, 0.9719, 0.9886, "
        "0.9111, 0.4220, 0.6667, 0.5455, 0.0000, 0.0000, 0.0000, 1.0000, 0.9661, 0.9661, "
        "1.0000, 0.8538, 0.0000, 0.0000, 1.0000, 1.0000, 1.0000, 0.0000, 0.0000, 0.0000, "
        "0.0000, 0.0000, 0.0625, 0.0000, 0.0000, 0.0000, 1.0000. What should be Y?"
    ),
    "TEP": (
        "Tell me if the value of Y is 0 or 1 or 4 or 5. If the features are: 1.0000, 83.0000, "
        "0.9257, 3666.8000, 4356.9000, 8.2511, 26.9010, 41.9320, 2682.4000, 76.7330, 120.3800, "
        "0.3046, 79.9720, 51.5360, 2607.7000, 24.1570, 49.1490, 3091.1000, 23.7010, 70.9100, "
        "363.3400, 326.2500, 95.0840, 76.3400, 30.3080, 9.0524, 26.8640, 6.8916, 20.0120, "
        "1.6396, 30.2820, 14.0840, 24.5430, 1.4694, 20.0290, 2.2003, 4.7404, 2.1987, 0.0303, "
        "0.9939, 0.1107, 54.2140, 43.2380, 61.6550, 52.3680, 91.0190, 55.0690, 18.8310, "
        "37.4680, 42.6210, 44.5650, 89.1600, 39.0930, 17.4510. What should be Y?"
    ),
}
EXPLAIN_REQUEST = (
    " Can you also give me the feature importance? If so, please provide the feature "
    "importance in a list format, and tell me which feature is the most important"
)


def latest_checkpoint(results_dir: Path) -> Path:
    """Return the checkpoint with the highest step.

    Args:
        results_dir: Output directory of the final training run.

    Returns:
        Path of the newest ``checkpoint-<step>`` directory.

    Raises:
        FileNotFoundError: If there is no checkpoint.
    """
    checkpoints = sorted(
        Path(results_dir).glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint in {results_dir}, run the 'train' step first"
        )
    return checkpoints[-1]


def explain_decision(
    llm: LLM, quantized: bool = True, max_new_tokens: int = 2000
) -> str:
    """Let the fine-tuned model classify a sample and explain its decision.

    Args:
        llm: Model wrapper of the dataset; its ``output_dir`` holds the adapter.
        quantized: Load the base model in 4-bit, as during training.
        max_new_tokens: Maximum length of the answer.

    Returns:
        The generated answer without the prompt.
    """
    checkpoint = latest_checkpoint(llm.output_dir)
    print(f"Loading adapter from {checkpoint}")

    tokenizer = llm.load_tokenizer()
    model = PeftModel.from_pretrained(llm.load_model(quantized=quantized), checkpoint)
    model.eval()

    question = SAMPLE_QUESTIONS[llm.name_data] + EXPLAIN_REQUEST
    prompt = DataPreprocessing.create_prompt(question)
    print("prompt:", prompt)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    response = tokenizer.decode(
        outputs[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )
    print("response:", response)
    return response
