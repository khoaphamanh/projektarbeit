"""Stratified k-fold cross-validation and Optuna hyperparameter search for the LLM."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import optuna
from optuna.trial import TrialState
from sklearn.model_selection import StratifiedKFold

from data.preprocessing import DataConfig, DataPreprocessing

from .llm import LLM, TrainConfig


def suggest_hyperparameters(trial: optuna.Trial, name_data: str) -> dict:
    """Sample one configuration from the search space.

    Names, ranges and order must stay fixed so that stored studies can be resumed.

    Args:
        trial: Current Optuna trial.
        name_data: ``"HST"`` or ``"TEP"``.

    Returns:
        The sampled hyperparameters.
    """
    params = {
        "lora_r": trial.suggest_int("lora_r", low=4, high=256, step=1),
        "lora_alpha": trial.suggest_int("lora_alpha", low=4, high=128, step=1),
        "lora_dropout": trial.suggest_float("lora_dropout", low=0.05, high=1, step=0.01),
        "normalize": trial.suggest_categorical("normalize", choices=[True, False]),
        "learning_rate": trial.suggest_float("learning_rate", low=1e-5, high=1e-2, step=1e-5),
    }
    # TEP has no meaningful feature names, so they are only searched on HST
    if name_data == "HST":
        params["name_feature"] = trial.suggest_categorical("name_feature", choices=[True, False])
    return params


def apply_hyperparameters(
    params: dict, data_cfg: DataConfig, train_cfg: TrainConfig
) -> tuple[DataConfig, TrainConfig]:
    """Copy tuned hyperparameters into the base configurations.

    Args:
        params: Hyperparameters from :func:`suggest_hyperparameters` or a stored trial.
        data_cfg: Base data options.
        train_cfg: Base training options.

    Returns:
        The updated ``(data_cfg, train_cfg)``.
    """
    data_cfg = replace(
        data_cfg,
        normalize=params["normalize"],
        name_feature=params.get("name_feature", False),
    )
    train_cfg = replace(
        train_cfg,
        lora_r=params["lora_r"],
        lora_alpha=params["lora_alpha"],
        lora_dropout=params["lora_dropout"],
        learning_rate=params["learning_rate"],
    )
    return data_cfg, train_cfg


class CrossValidation:
    """Tune the LLM with Optuna, scoring each trial by k-fold cross-validation.

    The objective is the mean validation loss over the folds. The study is
    stored in SQLite, so an interrupted search resumes where it stopped.

    Args:
        llm: Model wrapper trained on every fold.
        data: Loader of the dataset.
        data_cfg: Base data options; ``normalize`` and ``name_feature`` are tuned.
        train_cfg: Base training options; LoRA parameters and learning rate are tuned.
        n_splits: Number of folds.
        hpo_dir: Directory of ``hpo.db`` and the exported trials CSV.
        seed: Seed of the fold split and the sampler.
    """

    def __init__(
        self,
        llm: LLM,
        data: DataPreprocessing,
        data_cfg: DataConfig,
        train_cfg: TrainConfig,
        n_splits: int,
        hpo_dir: Path,
        seed: int = 1998,
    ):
        self.llm = llm
        self.data = data
        self.data_cfg = data_cfg
        self.train_cfg = train_cfg
        self.n_splits = n_splits
        self.seed = seed

        self.hpo_dir = Path(hpo_dir)
        self.hpo_dir.mkdir(parents=True, exist_ok=True)
        self.study_name = f"hpo_{llm.name_data}"
        self.storage = f"sqlite:///{self.hpo_dir / 'hpo.db'}"
        self.path_csv = self.hpo_dir / f"hpo_{llm.name_data}.csv"

    def cv(
        self,
        data_cfg: DataConfig,
        train_cfg: TrainConfig,
        trial: optuna.Trial | None = None,
    ) -> tuple[float, float]:
        """Cross-validate one configuration on the train set.

        Args:
            data_cfg: Data options.
            train_cfg: Training options.
            trial: Optuna trial used for pruning, if any.

        Returns:
            Mean validation ``(loss, accuracy)`` over the folds.
        """
        train_val, _ = self.data.load_data(data_cfg)
        answers = np.array(train_val["answer"])
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        losses, accuracies = [], []
        for index_split, (train_idx, val_idx) in enumerate(
            skf.split(np.zeros(len(answers)), answers)
        ):
            metrics = self.llm.run_classification(
                train_dataset=train_val.select(train_idx),
                test_dataset=train_val.select(val_idx),
                cfg=train_cfg,
                data_cfg=data_cfg,
                trial=trial,
                index_split=index_split,
                n_splits=self.n_splits,
            )
            losses.append(metrics["loss"])
            accuracies.append(metrics["accuracy"])

            prefix = f"Trial {trial.number} - " if trial is not None else ""
            print(
                f"{prefix}Split {index_split} - Loss val: {metrics['loss']:.4f}"
                f" - Accuracy val: {metrics['accuracy']:.4f}"
            )

        return float(np.mean(losses)), float(np.mean(accuracies))

    def objective(self, trial: optuna.Trial) -> float:
        """Optuna objective: mean validation loss of the sampled configuration.

        Args:
            trial: Current Optuna trial.

        Returns:
            Mean validation loss.
        """
        params = suggest_hyperparameters(trial, self.llm.name_data)
        data_cfg, train_cfg = apply_hyperparameters(params, self.data_cfg, self.train_cfg)
        loss, _ = self.cv(data_cfg, train_cfg, trial)
        return loss

    def load_study(self) -> optuna.Study:
        """Create the study or load it from the database.

        Returns:
            The study, minimizing the validation loss.
        """
        return optuna.create_study(
            direction="minimize",
            study_name=self.study_name,
            storage=self.storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=self.seed),
            pruner=optuna.pruners.MedianPruner(),
        )

    def optimize(self, n_trials: int) -> optuna.Study:
        """Run trials until ``n_trials`` are complete or pruned.

        If the previous run crashed or was killed during a trial, that trial's
        parameters are queued again first. All trials are exported to CSV.

        Args:
            n_trials: Number of finished trials to reach.

        Returns:
            The study.
        """
        study = self.load_study()
        finished = study.get_trials(
            deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)
        )
        n_remaining = n_trials - len(finished)

        if n_remaining > 0:
            last = study.trials[-1] if study.trials else None
            if finished and last.state in (TrialState.FAIL, TrialState.RUNNING):
                study.enqueue_trial(last.params)
            study.optimize(self.objective, n_trials=n_remaining)

        study.trials_dataframe().to_csv(self.path_csv, index=False)
        self.print_summary(study)
        return study

    @staticmethod
    def print_summary(study: optuna.Study) -> None:
        """Print trial counts and the best trial.

        Args:
            study: Study to summarise.
        """
        pruned = study.get_trials(deepcopy=False, states=(TrialState.PRUNED,))
        complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        print("Study statistics:")
        print(f"  Number of finished trials: {len(study.trials)}")
        print(f"  Number of pruned trials: {len(pruned)}")
        print(f"  Number of complete trials: {len(complete)}")

        if complete:
            print(f"  Best value: {study.best_value}")
            print("  Best params:")
            for key, value in study.best_params.items():
                print(f"    {key}: {value}")
