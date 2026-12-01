"""Download the HST and TEP datasets and store them as CSV files."""

import os
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent

# Direct download links (Seafile, Leibniz University Hannover)
URL_HST = "https://seafile.cloud.uni-hannover.de/f/23780066a22244899c94/?dl=1"
URL_TEP = "https://seafile.cloud.uni-hannover.de/f/98107a4c284f481eb6c0/?dl=1"

# CSV names of the TEP files, in the sorted order of the .RData files in the archive
TEP_FILES = [
    "test_normal.csv",
    "train_normal.csv",
    "test_anomaly.csv",
    "train_anomaly.csv",
]


def download_file(url: str, output_path: Path, chunk_size: int = 1 << 20) -> None:
    """Stream a file from ``url`` to ``output_path``.

    Args:
        url: Direct download link.
        output_path: Destination file.
        chunk_size: Bytes written per chunk.

    Raises:
        requests.HTTPError: If the server answers with an error status.
    """
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(output_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=chunk_size):
                file.write(chunk)


def download_hst(data_dir: Path = DATA_DIR) -> None:
    """Download the HST dataset to ``<data_dir>/HST/HST.csv`` if it is missing.

    Args:
        data_dir: Root directory of all datasets.
    """
    csv_path = Path(data_dir) / "HST" / "HST.csv"
    if csv_path.exists():
        print(f"{csv_path} is already downloaded")
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    download_file(URL_HST, csv_path)
    print(f"Downloaded {csv_path}")


def download_tep(data_dir: Path = DATA_DIR) -> None:
    """Download the TEP archive and convert its .RData files to CSV.

    The archive holds four .RData files. They are converted one by one, in
    sorted order, into the CSV names listed in ``TEP_FILES``. Requires ``rpy2``
    and a working R installation.

    Args:
        data_dir: Root directory of all datasets.
    """
    tep_dir = Path(data_dir) / "TEP"
    csv_paths = [tep_dir / name for name in TEP_FILES]
    if all(path.exists() for path in csv_paths):
        print(f"{tep_dir} is already downloaded")
        return

    # Only needed for the conversion
    import rpy2.robjects as robjects
    from rpy2.robjects import pandas2ri

    # Download and extract the archive
    tep_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tep_dir / "download.zip"
    download_file(URL_TEP, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(tep_dir)
    os.remove(zip_path)

    # Convert every .RData file to CSV
    pandas2ri.activate()
    r_data_paths = sorted(
        path for path in tep_dir.iterdir() if path.suffix.lower() in (".rdata", ".rda")
    )
    for r_data_path, csv_path in tqdm(
        zip(r_data_paths, csv_paths), total=len(csv_paths), desc="Convert TEP"
    ):
        object_names = robjects.r["load"](str(r_data_path))  # names of loaded objects
        df = pandas2ri.rpy2py(robjects.r[str(object_names[0])])
        df.to_csv(csv_path, index=False)

        robjects.r("rm(list = ls())")  # free R memory
        os.remove(r_data_path)
        print(f"Converted {r_data_path.name} -> {csv_path}")


def download_data(name_data: str, data_dir: Path = DATA_DIR) -> None:
    """Download one dataset if it is not available yet.

    Args:
        name_data: ``"HST"`` or ``"TEP"``.
        data_dir: Root directory of all datasets.

    Raises:
        ValueError: If ``name_data`` is unknown.
    """
    if name_data == "HST":
        download_hst(data_dir)
    elif name_data == "TEP":
        download_tep(data_dir)
    else:
        raise ValueError(f"Unknown dataset {name_data!r}, choose 'HST' or 'TEP'")
