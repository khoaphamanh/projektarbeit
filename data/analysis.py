"""Load the raw CSV files of a dataset and describe their content."""

from pathlib import Path

import pandas as pd

from .download_data import DATA_DIR, download_data


class DataAnalysis:
    """Load and describe the raw CSV files of the HST or TEP dataset.

    The dataset is downloaded on first use.

    Args:
        name_data: ``"HST"`` or ``"TEP"``.
        data_dir: Root directory of all datasets.

    Attributes:
        path_name_data_directory: Directory holding the CSV files of the dataset.
    """

    def __init__(self, name_data: str, data_dir: Path = DATA_DIR):
        self.name_data = name_data
        self.path_name_data_directory = Path(data_dir) / name_data
        download_data(name_data, data_dir)

    def analysis(self, extracted_label=None, print_out=False) -> dict:
        """Analyse every CSV file of the dataset.

        Args:
            extracted_label: Keep only rows with these labels; ``None`` keeps all.
            print_out: Print the statistics of each file.

        Returns:
            Mapping from CSV file name to the result of :meth:`csv_analysis`.
        """
        csv_files = sorted(
            path.name for path in self.path_name_data_directory.glob("*.csv")
        )
        return {
            file_name: self.csv_analysis(file_name, extracted_label, print_out)
            for file_name in csv_files
        }

    def csv_analysis(self, file_csv_name, extracted_label=None, print_out=False) -> dict:
        """Load one CSV file and compute its statistics.

        HST stores the label in the last column, TEP in the first column.
        Integer columns count as categorical, float columns as continuous.

        Args:
            file_csv_name: Name of the CSV file inside the dataset directory.
            extracted_label: Keep only rows with these labels; ``None`` keeps all.
            print_out: Print the statistics.

        Returns:
            Statistics of the file plus the features ``X_df`` and labels ``y_df``.
        """
        df = pd.read_csv(self.path_name_data_directory / file_csv_name)

        # Split features and label
        if self.name_data == "HST":
            X, y = df.iloc[:, :-1], df.iloc[:, -1]
        else:
            X, y = df.iloc[:, 1:], df.iloc[:, 0]

        stats = {
            "name_csv": file_csv_name,
            "num_instances": len(X),
            "num_features": X.shape[1],
        }

        # Keep only the requested labels
        if extracted_label is not None:
            mask = y.isin(extracted_label)
            X, y = X[mask], y[mask]
            present = set(y.tolist())
            stats["num_instances_extracted"] = len(X)
            stats["extracted_label"] = extracted_label
            stats["available_label"] = [l for l in extracted_label if l in present]

        # Label distribution
        stats["num_unique_label"] = y.nunique()
        stats["unique_label"] = y.unique()
        stats["num_instances_each_label"] = y.value_counts().tolist()

        # Feature types: integer -> categorical, float -> continuous
        categorical = [c for c in X.columns if pd.api.types.is_integer_dtype(X[c])]
        continuous = [c for c in X.columns if pd.api.types.is_float_dtype(X[c])]
        stats["feature_name"] = X.columns.tolist()
        stats["continuous_features"] = continuous
        stats["num_continuous_features"] = len(continuous)
        stats["categorical_features"] = categorical
        stats["num_categorical_features"] = len(categorical)
        stats["num_unique_categorical_features"] = [X[c].nunique() for c in categorical]

        if print_out:
            for key, value in stats.items():
                print(f"{key}: {value}")
            print()

        stats["X_df"] = X
        stats["y_df"] = y
        return stats
