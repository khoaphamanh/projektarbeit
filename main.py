"""Run the full experiment for one dataset.

Steps (run in this order):
    hpo        Optuna search scored by 5-fold cross-validation (resumable).
    train      Fine-tune with the best parameters and evaluate on the test set.
    baselines  Train classic ML models on the same split.
    explain    Ask the fine-tuned model to explain one prediction.

Examples:
    python main.py -d HST
    python main.py -d TEP --steps train explain
"""

import os

# Set before CUDA is initialised
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from optuna.trial import TrialState

from data.download_data import DATA_DIR
from data.preprocessing import DataConfig, DataPreprocessing
from models.cv import CrossValidation, apply_hyperparameters
from models.explain_decision import explain_decision
from models.llm import LLAMA_2, LLM, MODELS_DIR, TrainConfig, set_random_seed
from models.ml_models import compare_ml_models

STEPS = ("hpo", "train", "baselines", "explain")


@dataclass
class ExperimentConfig:
    """All settings of one experiment.

    Attributes:
        name_data: ``"HST"`` or ``"TEP"``.
        data: Base data options.
        train: Base training options.
        seed: Global random seed.
        n_trials: Number of finished HPO trials to reach.
        n_splits: Number of cross-validation folds.
        model_name: Hugging Face id of the base model.
        data_dir: Root directory of the datasets.
        output_dir: Root directory of ``hpo/<name_data>`` and ``results_<name_data>``.
    """

    name_data: str
    data: DataConfig
    train: TrainConfig
    seed: int = 1998
    n_trials: int = 100
    n_splits: int = 5
    model_name: str = LLAMA_2
    data_dir: Path = DATA_DIR
    output_dir: Path = MODELS_DIR

    @property
    def hpo_dir(self) -> Path:
        """Directory of the Optuna database and trials CSV."""
        return Path(self.output_dir) / "hpo" / self.name_data

    @property
    def results_dir(self) -> Path:
        """Directory of the final adapter checkpoint."""
        return Path(self.output_dir) / f"results_{self.name_data}"


def default_config(name_data: str) -> ExperimentConfig:
    """Return the settings used in the report.

    HST keeps 300 balanced instances (240 train / 60 test). TEP keeps labels
    0, 1, 4 and 5 with 400 train and 160 test instances.

    Args:
        name_data: ``"HST"`` or ``"TEP"``.

    Returns:
        The experiment configuration.
    """
    if name_data == "HST":
        data = DataConfig(downsampling_n_instances=300)
    else:
        data = DataConfig(
            extracted_label=[0, 1, 4, 5],
            downsampling_n_instances_train=400,
            downsampling_n_instances_test=160,
        )
    train = TrainConfig(
        quantized=True,
        batch_size=1,
        gradient_accumulation_steps=1,
        max_new_tokens=5,
        epochs=20,
    )
    return ExperimentConfig(name_data=name_data, data=data, train=train)


def train_best_model(cv: CrossValidation, cfg: ExperimentConfig) -> dict:
    """Fine-tune with the best HPO parameters on the full train set.

    Args:
        cv: Cross-validation object holding the study, model and data.
        cfg: Experiment settings.

    Returns:
        Metrics on the test set.

    Raises:
        RuntimeError: If the study has no completed trial yet.
    """
    study = cv.load_study()
    if not study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
        raise RuntimeError(f"No completed trial in {cv.storage}, run the 'hpo' step first")

    data_cfg, train_cfg = apply_hyperparameters(study.best_params, cfg.data, cfg.train)
    train_cfg = replace(train_cfg, batch_size=cv.llm.batch_size_for_vram(), save_model=True)

    train_dataset, test_dataset = cv.data.load_data(data_cfg)
    metrics = cv.llm.run_classification(train_dataset, test_dataset, train_cfg, data_cfg)

    for key, value in metrics.items():
        print(f"{key}: {value}")
    return metrics


def build(cfg: ExperimentConfig) -> CrossValidation:
    """Create the data loader, the model wrapper and the HPO driver.

    Downloads the dataset if it is missing. The base model is loaded later,
    once per training run.

    Args:
        cfg: Experiment settings.

    Returns:
        The cross-validation object; it also holds ``data`` and ``llm``.
    """
    data = DataPreprocessing(cfg.name_data, seed=cfg.seed, data_dir=cfg.data_dir)
    llm = LLM(cfg.name_data, seed=cfg.seed, model_name=cfg.model_name, output_dir=cfg.results_dir)
    return CrossValidation(
        llm, data, cfg.data, cfg.train, n_splits=cfg.n_splits, hpo_dir=cfg.hpo_dir, seed=cfg.seed
    )


def run(cfg: ExperimentConfig, steps=STEPS) -> None:
    """Run the selected pipeline steps.

    Args:
        cfg: Experiment settings.
        steps: Steps to run, see ``STEPS``.
    """
    print("name_data:", cfg.name_data)
    set_random_seed(cfg.seed)
    cv = build(cfg)

    if "hpo" in steps:
        cv.optimize(cfg.n_trials)

    if "train" in steps:
        train_best_model(cv, cfg)

    if "baselines" in steps:
        print(compare_ml_models(cv.data, cfg.data).to_string(index=False))

    if "explain" in steps:
        explain_decision(cv.llm, quantized=cfg.train.quantized)


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-d",
        "--data_name",
        choices=["HST", "TEP"],
        default="HST",
        help="dataset to use (default: HST)",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=STEPS,
        default=list(STEPS),
        help="steps to run (default: all)",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=100,
        help="number of finished HPO trials to reach (default: 100)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = replace(default_config(args.data_name), n_trials=args.n_trials)
    run(config, steps=args.steps)
