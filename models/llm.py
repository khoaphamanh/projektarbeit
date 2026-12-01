"""Fine-tune Llama-2 with (Q)LoRA to classify faults from text prompts."""

import gc
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
import torch
import transformers
import wandb
from datasets import Dataset
from peft import LoraConfig
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

from data.preprocessing import DataConfig

MODELS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODELS_DIR.parent

LLAMA_2 = "meta-llama/Llama-2-7b-chat-hf"
WANDB_PROJECT = "projektarbeit_khoa_quy"  # final runs; HPO runs use projektarbeit_cv_<data>

LABEL_PATTERN = re.compile(r"Y\s*=\s*(-?\d+(\.\d+)?)")
NO_LABEL = "Y = 99"  # prediction when the response holds no label


@dataclass
class TrainConfig:
    """Fine-tuning options.

    Attributes:
        lora_r: Rank of the LoRA matrices.
        lora_alpha: LoRA scaling factor.
        lora_dropout: Dropout of the LoRA layers.
        quantized: Load the base model in 4-bit NF4 (QLoRA); needs a CUDA GPU.
        batch_size: Train batch size per device.
        gradient_accumulation_steps: Batches per optimizer step.
        learning_rate: Learning rate.
        lr_scheduler_type: Learning rate schedule.
        max_new_tokens: Tokens generated to read the predicted label.
        epochs: Number of training epochs.
        save_model: Save the LoRA adapter after every epoch (only the last is kept).
    """

    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    quantized: bool = False
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "constant"
    max_new_tokens: int = 5
    epochs: int = 10
    save_model: bool = False


def set_random_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch and make cuDNN deterministic.

    Args:
        seed: Random seed.
    """
    transformers.set_seed(seed)  # random, numpy, torch and all GPUs
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LLM:
    """Fine-tune Llama-2 with LoRA and evaluate it as a classifier.

    The label is read from the generated text (``Y = <label>``) and compared
    with the ground truth.

    Args:
        name_data: ``"HST"`` or ``"TEP"``; used for run names and batch size.
        seed: Random seed of training and data order.
        model_name: Hugging Face id of the base model.
        output_dir: Directory for adapter checkpoints. Defaults to
            ``models/results_<name_data>``.

    Attributes:
        device: CUDA if available, otherwise CPU.
        gpus: ``id``, ``name`` and ``vram_gb`` of every visible GPU.
        total_vram: VRAM summed over all GPUs in GB.
    """

    def __init__(
        self,
        name_data: str,
        seed: int = 1998,
        model_name: str = LLAMA_2,
        output_dir: Path | None = None,
    ):
        self.name_data = name_data
        self.seed = seed
        self.model_name = model_name
        self.output_dir = Path(output_dir or MODELS_DIR / f"results_{name_data}")

        # Spread the model over all GPUs, or keep it on the CPU
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.device_map = "auto" if cuda else "cpu"

        self.gpus = [
            {
                "id": i,
                "name": torch.cuda.get_device_name(i),
                "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2),
            }
            for i in range(torch.cuda.device_count())
        ]
        self.total_vram = sum(gpu["vram_gb"] for gpu in self.gpus)
        print("gpus:", self.gpus)

    def load_model(self, quantized: bool = False):
        """Load the base model.

        Args:
            quantized: Load the weights in 4-bit NF4 for QLoRA.

        Returns:
            The causal language model.
        """
        quantization_config = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            if quantized
            else None
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map=self.device_map,
        )
        model.config.use_cache = False  # not compatible with gradient checkpointing
        model.config.pretraining_tp = 1  # exact instead of sliced linear layers
        return model

    def load_tokenizer(self):
        """Load the tokenizer, padding on the right with the EOS token.

        Returns:
            The tokenizer of the base model.
        """
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        return tokenizer

    @staticmethod
    def load_peft_config(cfg: TrainConfig) -> LoraConfig:
        """Build the LoRA configuration.

        Args:
            cfg: Training options holding the LoRA parameters.

        Returns:
            LoRA configuration for causal language modelling.
        """
        return LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

    def load_training_arguments(self, cfg: TrainConfig, run_name: str) -> SFTConfig:
        """Build the trainer arguments.

        Args:
            cfg: Training options.
            run_name: Name of the W&B run.

        Returns:
            Arguments for :class:`trl.SFTTrainer`.
        """
        on_gpu = self.device.type == "cuda"
        return SFTConfig(
            output_dir=str(self.output_dir),
            run_name=run_name,
            seed=self.seed,
            data_seed=self.seed,
            report_to="wandb",
            dataset_text_field="text",
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type=cfg.lr_scheduler_type,
            optim="paged_adamw_32bit" if cfg.quantized else "adamw_torch",
            group_by_length=True,
            gradient_checkpointing=True,
            fp16=on_gpu,  # mixed precision needs CUDA
            use_cpu=not on_gpu,
            logging_strategy="epoch",
            save_strategy="epoch" if cfg.save_model else "no",
            save_total_limit=1,
        )

    def batch_size_for_vram(self) -> int:
        """Pick the train batch size of the final run from the available VRAM.

        Returns:
            1 below 11 GB, 3 below 24 GB, otherwise 6 for TEP and 8 for HST.
        """
        if self.total_vram < 11:
            return 1
        if self.total_vram < 24:
            return 3
        return 6 if self.name_data == "TEP" else 8

    def run_classification(
        self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        cfg: TrainConfig,
        data_cfg: DataConfig | None = None,
        trial: optuna.Trial | None = None,
        index_split: int | None = None,
        n_splits: int | None = None,
    ) -> dict:
        """Fine-tune on ``train_dataset`` and evaluate on ``test_dataset``.

        Train and test metrics are logged to W&B after every epoch. With a
        ``trial`` the run is part of the HPO: the test set is the validation
        fold and its loss is reported to Optuna for pruning.

        Args:
            train_dataset: Prompt dataset to train on.
            test_dataset: Prompt dataset to evaluate on.
            cfg: Training options.
            data_cfg: Data options; only logged.
            trial: Optuna trial during HPO, ``None`` for the final run.
            index_split: Index of the cross-validation fold.
            n_splits: Number of cross-validation folds.

        Returns:
            Metrics on ``test_dataset``, see :meth:`compute_metrics_on_dataset`.

        Raises:
            optuna.TrialPruned: If the trial is pruned.
        """
        if trial is None:
            project = WANDB_PROJECT
            name_run = f"{self.name_data}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
        else:
            project = f"projektarbeit_cv_{self.name_data}"
            name_run = f"{self.name_data}_trial_{trial.number}_split_{index_split}"

        model = self.load_model(quantized=cfg.quantized)
        tokenizer = self.load_tokenizer()
        args = self.load_training_arguments(cfg, run_name=name_run)
        callback_kwargs = dict(llm=self, tokenizer=tokenizer, cfg=cfg)

        torch.manual_seed(self.seed)  # reproducible LoRA initialisation
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            peft_config=self.load_peft_config(cfg),
            callbacks=[
                MetricsCallback(dataset=train_dataset, mode="train", **callback_kwargs),
                MetricsCallback(
                    dataset=test_dataset,
                    mode="test" if trial is None else "eval_hpo",
                    trial=trial,
                    index_split=index_split,
                    **callback_kwargs,
                ),
            ],
        )

        # Parameter count after LoRA was added
        total_params = sum(p.numel() for p in trainer.model.parameters())
        trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable %: {100 * trainable_params / total_params:.4f}%")

        config = {
            **asdict(cfg),
            **(asdict(data_cfg) if data_cfg else {}),
            "name_data": self.name_data,
            "name_pretrained_model": self.model_name,
            "optim": args.optim.value,
            "fp16": args.fp16,
            "output_dir": args.output_dir,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "n_instances_train": len(train_dataset),
            "n_instances_test": len(test_dataset),
            "n_splits": n_splits,
            "index_split": index_split,
            "n_gpus": len(self.gpus),
            "gpus": self.gpus,
            "seed": self.seed,
            "name_run": name_run,
            "project": project,
        }
        for key in sorted(config):
            print(f"{key}: {config[key]}")

        wandb.init(
            project=project,
            name=name_run,
            config={"aa_dict_hyperparameters": config},
            settings=wandb.Settings(code_dir=str(PROJECT_DIR)),
            save_code=True,
        )
        try:
            trainer.train()
            return self.evaluation(
                model=trainer.model,
                tokenizer=tokenizer,
                dataset=test_dataset,
                max_new_tokens=cfg.max_new_tokens,
                batch_size=cfg.batch_size,
            )
        finally:
            # Also runs on pruning, so the next fold starts with free memory
            wandb.finish()
            del trainer, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def compute_metrics_on_dataset(
        self, model, tokenizer, dataset: Dataset, max_new_tokens: int, batch_size: int
    ) -> dict:
        """Compute loss and accuracy of the model on a prompt dataset.

        The loss is the language-modelling loss on the full training prompt.
        The prediction is generated greedily from the inference prompt.

        Args:
            model: Model to evaluate.
            tokenizer: Tokenizer of the model.
            dataset: Prompt dataset with ``text``, ``question`` and ``answer``.
            max_new_tokens: Tokens to generate per answer.
            batch_size: Evaluation batch size.

        Returns:
            ``accuracy``, mean ``loss``, ``class_accuracy`` and the label lists
            ``y_true`` and ``y_pred`` (e.g. ``"Y = 1"``).
        """
        model.eval()
        y_true, y_pred, losses = [], [], []

        with torch.inference_mode():
            for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
                # Loss on the full prompt
                encoded = tokenizer(
                    batch["text"], return_tensors="pt", padding=True, truncation=True
                ).to(self.device)
                losses.append(model(**encoded, labels=encoded.input_ids).loss.item())

                # Greedy answer to the question
                inputs = tokenizer(
                    batch["question"], return_tensors="pt", padding=True, truncation=True
                ).to(self.device)
                outputs = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False
                )
                new_tokens = outputs[:, inputs.input_ids.shape[1]:]  # drop the prompt
                responses = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

                y_pred += self.extract_label_from_response(responses)
                y_true += self.extract_label_from_response(batch["answer"])

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "loss": float(np.mean(losses)),
            "class_accuracy": self.class_wise_accuracy(y_true, y_pred),
            "y_true": y_true,
            "y_pred": y_pred,
        }

    def evaluation(
        self, model, tokenizer, dataset: Dataset, max_new_tokens: int, batch_size: int
    ) -> dict:
        """Evaluate after training and print the results.

        Args:
            model: Trained model.
            tokenizer: Tokenizer of the model.
            dataset: Prompt dataset to evaluate on.
            max_new_tokens: Tokens to generate per answer.
            batch_size: Evaluation batch size.

        Returns:
            Metrics, see :meth:`compute_metrics_on_dataset`.
        """
        print("\n[Evaluation] Running evaluation loop...")
        start = datetime.now()
        metrics = self.compute_metrics_on_dataset(
            model, tokenizer, dataset, max_new_tokens, batch_size
        )
        seconds = (datetime.now() - start).total_seconds()

        print(f"[Evaluation] Accuracy: {metrics['accuracy']:.4f}")
        print(f"[Evaluation] Loss: {metrics['loss']:.4f}")
        print(f"[Evaluation] Time taken: {seconds:.2f}s")
        for label, acc in metrics["class_accuracy"].items():
            print(f"[Evaluation] Accuracy for class {label}: {acc:.4f}")
        return metrics

    @staticmethod
    def extract_label_from_response(texts) -> list[str]:
        """Find the first ``Y = <number>`` in every text.

        Args:
            texts: Generated responses or ground-truth answers.

        Returns:
            The matched labels, ``NO_LABEL`` where nothing matched.
        """
        matches = (LABEL_PATTERN.search(text) for text in texts)
        return [match.group() if match else NO_LABEL for match in matches]

    @staticmethod
    def class_wise_accuracy(y_true, y_pred) -> dict:
        """Compute the accuracy of every true class.

        Args:
            y_true: Ground-truth labels.
            y_pred: Predicted labels.

        Returns:
            Mapping from label (e.g. ``"Y = 1"``) to its accuracy.
        """
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        return {
            str(label): float(np.mean(y_pred[y_true == label] == label))
            for label in np.unique(y_true)
        }


class MetricsCallback(TrainerCallback):
    """Evaluate on a dataset after every epoch, log to W&B and handle pruning.

    Args:
        llm: Owner of the evaluation code.
        tokenizer: Tokenizer of the model.
        dataset: Prompt dataset to evaluate on.
        cfg: Training options (``max_new_tokens`` and ``epochs`` are used).
        mode: Prefix of the logged metrics, e.g. ``"train"`` or ``"test"``.
        trial: Optuna trial to report the loss to, ``None`` to skip pruning.
        index_split: Cross-validation fold, used for the Optuna step.
    """

    def __init__(
        self,
        llm: LLM,
        tokenizer,
        dataset: Dataset,
        cfg: TrainConfig,
        mode: str = "train",
        trial: optuna.Trial | None = None,
        index_split: int | None = None,
    ):
        self.llm = llm
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.max_new_tokens = cfg.max_new_tokens
        self.epochs = cfg.epochs
        self.mode = mode
        self.trial = trial
        self.index_split = index_split

    def on_epoch_end(self, args, state, control, **kwargs):
        """Compute and log the metrics; prune the trial if it does not improve.

        Raises:
            optuna.TrialPruned: If Optuna prunes the trial, the loss is NaN or
                the accuracy is zero.
        """
        print(f"\n[MetricsCallback] Epoch {state.epoch} ended. Computing {self.mode} metrics...")
        metrics = self.llm.compute_metrics_on_dataset(
            model=kwargs["model"],
            tokenizer=self.tokenizer,
            dataset=self.dataset,
            max_new_tokens=self.max_new_tokens,
            batch_size=args.per_device_train_batch_size * 4,
        )
        accuracy, loss = metrics["accuracy"], metrics["loss"]
        print(f"[MetricsCallback] Accuracy: {accuracy:.4f}")
        print(f"[MetricsCallback] Loss: {loss:.4f}")
        for label, acc in metrics["class_accuracy"].items():
            print(f"[MetricsCallback] Class {label} accuracy: {acc:.4f}")

        if wandb.run:
            log = {
                f"{self.mode}_custom_accuracy": accuracy,
                f"{self.mode}_custom_loss": loss,
                "epoch": state.epoch,
            }
            for label, acc in metrics["class_accuracy"].items():
                class_id = label.split("=")[-1].strip()
                log[f"{self.mode}_class_{class_id}_custom_accuracy"] = acc
            wandb.log(log, step=state.global_step)

        if self.trial is None:
            return

        # One continuous step axis over all folds
        step = self.epochs * self.index_split + round(state.epoch)
        self.trial.report(loss, step=step)
        if self.trial.should_prune() or np.isnan(loss) or accuracy == 0:
            print(
                f"[MetricsCallback] Trial {self.trial.number} pruned "
                f"at split {self.index_split} epoch {state.epoch}"
            )
            raise optuna.TrialPruned()
