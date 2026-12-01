"""Prepare train/test sets: downsampling, normalization and conversion to Llama-2 prompts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .analysis import DataAnalysis
from .download_data import DATA_DIR

FULL_NAMES = {
    "HST": "High-speed Train Braking System Fault Detection Dataset",
    "TEP": "Tennessee Eastman Process Simulation Dataset",
}


@dataclass
class DataConfig:
    """Options that control how a dataset is prepared.

    Attributes:
        extracted_label: Keep only these labels; ``None`` keeps all.
        normalize: Min-max scale the features to [0, 1], fitted on the train split.
        downsampling_n_instances: Stratified sample size taken before the
            train/test split (HST).
        downsampling_n_instances_train: Stratified train sample size taken after
            the split (TEP, needs ``downsampling_n_instances_test`` too).
        downsampling_n_instances_test: Stratified test sample size taken after
            the split (TEP, needs ``downsampling_n_instances_train`` too).
        name_feature: Write the feature names into the prompt.
        save_data: Cache the prompt datasets on disk and reuse them. The cache
            is keyed by dataset name and seed only, so delete it after
            changing any other option.
    """

    extracted_label: list[int] | None = None
    normalize: bool = False
    downsampling_n_instances: int | None = None
    downsampling_n_instances_train: int | None = None
    downsampling_n_instances_test: int | None = None
    name_feature: bool = False
    save_data: bool = False


class DataPreprocessing(DataAnalysis):
    """Build train/test sets either as Llama-2 prompts or as plain arrays.

    HST comes as one table and is split 80/20 (stratified) here. TEP already
    comes split into ``train_*`` and ``test_*`` files.

    Args:
        name_data: ``"HST"`` or ``"TEP"``.
        seed: Seed for sampling and splitting.
        data_dir: Root directory of all datasets.
    """

    def __init__(self, name_data: str, seed: int = 1998, data_dir: Path = DATA_DIR):
        super().__init__(name_data, data_dir)
        self.seed = seed
        self.train_size = 0.8

    def load_data(self, cfg: DataConfig, convert_to_text: bool = True):
        """Load the train and test sets.

        Args:
            cfg: Data preparation options.
            convert_to_text: Return prompt datasets instead of arrays.

        Returns:
            ``(train, test)``. With ``convert_to_text`` these are
            :class:`datasets.Dataset` objects with the columns ``text``,
            ``question`` and ``answer``; otherwise dicts with the keys
            ``X_train``/``y_train`` and ``X_test``/``y_test``.
        """
        use_cache = cfg.save_data and convert_to_text
        path_train = self.path_name_data_llm_format_directory("train")
        path_test = self.path_name_data_llm_format_directory("test")

        if use_cache and path_train.exists() and path_test.exists():
            return (
                Dataset.load_from_disk(str(path_train)),
                Dataset.load_from_disk(str(path_test)),
            )

        train, test = self.create_dataset(cfg, convert_to_text)
        if use_cache:
            train.save_to_disk(str(path_train))
            test.save_to_disk(str(path_test))
        return train, test

    def create_dataset(self, cfg: DataConfig, convert_to_text: bool = True):
        """Build the train and test sets from the raw CSV files.

        Args:
            cfg: Data preparation options.
            convert_to_text: Return prompt datasets instead of arrays.

        Returns:
            ``(train, test)`` as described in :meth:`load_data`.
        """
        files = self.analysis(extracted_label=cfg.extracted_label)

        if self.name_data == "HST":
            hst = files[f"{self.name_data}.csv"]
            X_train, X_test, y_train, y_test = self.preprocessing_before_train_test_split(
                hst["X_df"], hst["y_df"], cfg.downsampling_n_instances
            )
        else:
            # TEP is already split into train_* and test_* files
            train = [f for name, f in files.items() if name.startswith("train")]
            test = [f for name, f in files.items() if not name.startswith("train")]
            X_train = pd.concat([f["X_df"] for f in train])
            y_train = pd.concat([f["y_df"] for f in train])
            X_test = pd.concat([f["X_df"] for f in test])
            y_test = pd.concat([f["y_df"] for f in test])

        return self.preprocessing_after_train_test_split(
            X_train, X_test, y_train, y_test, cfg, convert_to_text
        )

    def preprocessing_before_train_test_split(
        self, X_df: pd.DataFrame, y_df: pd.Series, downsampling_n_instances=None
    ):
        """Downsample, drop constant columns and split into train and test.

        Args:
            X_df: Features.
            y_df: Labels.
            downsampling_n_instances: Stratified sample size; ``None`` keeps all rows.

        Returns:
            ``(X_train, X_test, y_train, y_test)``.
        """
        if isinstance(downsampling_n_instances, int):
            X_df, y_df = self.stratified_downsampling(X_df, y_df, downsampling_n_instances)

        X_df = X_df.loc[:, X_df.nunique() > 1]  # drop constant columns
        return self.train_test_split_dataset(X_df, y_df)

    def preprocessing_after_train_test_split(
        self, X_train, X_test, y_train, y_test, cfg: DataConfig, convert_to_text=True
    ):
        """Downsample, normalize and optionally convert the splits to prompts.

        Args:
            X_train: Train features.
            X_test: Test features.
            y_train: Train labels.
            y_test: Test labels.
            cfg: Data preparation options.
            convert_to_text: Return prompt datasets instead of arrays.

        Returns:
            ``(train, test)`` as described in :meth:`load_data`.
        """
        n_train = cfg.downsampling_n_instances_train
        n_test = cfg.downsampling_n_instances_test
        if isinstance(n_train, int) and isinstance(n_test, int):
            X_train, y_train = self.stratified_downsampling(X_train, y_train, n_train)
            X_test, y_test = self.stratified_downsampling(X_test, y_test, n_test)

        # Read the names before normalization turns the frames into arrays
        feature_names = X_train.columns.tolist() if cfg.name_feature else None

        if cfg.normalize:
            X_train, X_test = self.normalization(X_train, X_test)

        X_train, X_test = np.asarray(X_train), np.asarray(X_test)
        y_train, y_test = np.asarray(y_train), np.asarray(y_test)

        if not convert_to_text:
            return (
                {"X_train": X_train, "y_train": y_train},
                {"X_test": X_test, "y_test": y_test},
            )

        system_behavior = self.system_behavior(normalize=cfg.normalize)
        train = self.convert_df_to_text(X_train, y_train, feature_names, system_behavior)
        test = self.convert_df_to_text(X_test, y_test, feature_names, system_behavior)
        return train, test

    def stratified_downsampling(
        self, X_df: pd.DataFrame, y_df: pd.Series, downsampling_n_instances: int
    ):
        """Draw the same number of rows for every label.

        Args:
            X_df: Features.
            y_df: Labels.
            downsampling_n_instances: Total number of rows to keep.

        Returns:
            ``(X_df, y_df)`` with ``downsampling_n_instances // n_labels`` rows per label.
        """
        n_per_label = downsampling_n_instances // y_df.nunique()

        X_parts, y_parts = [], []
        for label in y_df.unique():
            mask = y_df == label
            # Same seed and same length, so X and y get the same rows
            X_parts.append(X_df[mask].sample(n=n_per_label, random_state=self.seed))
            y_parts.append(y_df[mask].sample(n=n_per_label, random_state=self.seed))

        return pd.concat(X_parts), pd.concat(y_parts)

    def train_test_split_dataset(self, X_df: pd.DataFrame, y_df: pd.Series):
        """Split into train and test, stratified by label.

        Args:
            X_df: Features.
            y_df: Labels.

        Returns:
            ``(X_train, X_test, y_train, y_test)``.
        """
        return train_test_split(
            X_df,
            y_df,
            train_size=self.train_size,
            random_state=self.seed,
            stratify=y_df,
        )

    @staticmethod
    def normalization(X_train: pd.DataFrame, X_test: pd.DataFrame):
        """Min-max scale both splits with a scaler fitted on the train split.

        Args:
            X_train: Train features.
            X_test: Test features.

        Returns:
            ``(X_train, X_test)`` as scaled arrays.
        """
        scaler = MinMaxScaler().fit(X_train)
        return scaler.transform(X_train), scaler.transform(X_test)

    def convert_df_to_text(
        self, X_array, y_array, feature_names, system_behavior
    ) -> Dataset:
        """Turn every row into a question/answer prompt.

        Example question::

            Tell me if the value of Y is 0 or 1. If the features are: 0.1000, 0.5000.
            What should be Y?

        With feature names, ``If the features are: ...`` becomes
        ``If feature a = 0.1000, feature b = 0.5000``.

        Args:
            X_array: Features, one row per instance.
            y_array: Labels.
            feature_names: Feature names to show, or ``None`` to show values only.
            system_behavior: System prompt of the training text.

        Returns:
            Dataset with the columns ``text`` (full training prompt with answer),
            ``question`` (inference prompt without system prompt) and
            ``answer`` (e.g. ``"Y = 1"``).
        """
        labels = " or ".join(map(str, np.unique(y_array).astype(int).tolist()))

        records = []
        for x, y in zip(X_array, y_array):
            if feature_names is None:
                values = ", ".join(f"{v:.4f}" for v in x)
                question = (
                    f"Tell me if the value of Y is {labels}. "
                    f"If the features are: {values}. What should be Y?"
                )
            else:
                values = ", ".join(
                    f"feature {name} = {v:.4f}" for name, v in zip(feature_names, x)
                )
                question = f"Tell me if the value of Y is {labels}. If {values}. What should be Y?"

            answer = f"Y = {int(y)}"
            records.append(
                {
                    "text": self.create_prompt(question, answer, system_behavior),
                    "question": self.create_prompt(question),
                    "answer": answer,
                }
            )

        return Dataset.from_list(records)

    @staticmethod
    def create_prompt(question, answer=None, system_behavior=None) -> str:
        """Wrap a question in the Llama-2 chat template.

        Args:
            question: User message.
            answer: Model answer; together with ``system_behavior`` it gives the
                full training prompt.
            system_behavior: System prompt.

        Returns:
            The training prompt if ``answer`` and ``system_behavior`` are given,
            otherwise the inference prompt ``<s>[INST] question [/INST]``.
        """
        if answer is not None and system_behavior is not None:
            return f"<s>[INST] <<SYS>> {system_behavior} <</SYS>> {question} [/INST] {answer} </s>"
        return f"<s>[INST] {question} [/INST]"

    def system_behavior(self, normalize: bool = False) -> str:
        """Build the system prompt, taken from the reference paper.

        Args:
            normalize: Mention that the values are scaled to [0, 1].

        Returns:
            The system prompt.
        """
        name_full_data = FULL_NAMES[self.name_data]
        text_normalize = (
            "The following is the data after normalization, "
            "with the numerical values ranging between 0 and 1."
            if normalize
            else ""
        )
        return (
            f"You are an expert in fault diagnosis of chemical plants operation. "
            f"You master the reaction process and control structures in the {name_full_data}. "
            f"You are capable of accurately determining the plant process state based on given variables and their values. "
            f"Below is a sample of the {name_full_data} monitoring.{text_normalize} "
            f"Please determine the process state based on your knowledge "
            f"of the {name_full_data} and the given data."
        )

    def path_name_data_llm_format_directory(self, kind: str) -> Path:
        """Return the cache directory of the prompt dataset.

        Args:
            kind: ``"train"`` or ``"test"``.

        Returns:
            Path like ``<data_dir>/HST/HST_1998_train_llm_format``.
        """
        return self.path_name_data_directory / f"{self.name_data}_{self.seed}_{kind}_llm_format"
