
"""Download OrbitGuard datasets from Hugging Face."""

import logging
import os
import urllib.request
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger("orbitguard.dataset_downloader")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

REPOSITORY = "Mishra74/orbitguard-data"
BASE_URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/main"

DATASETS = [
    "train_data.csv",
    "test_data.csv",
]


def download_file(filename: str) -> None:
    """Download one dataset file safely."""

    url = f"{BASE_URL}/{filename}?download=true"
    destination = DATA_DIR / filename
    temporary_file = DATA_DIR / f"{filename}.part"

    logger.info("Downloading %s...", filename)

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "OrbitGuard-Dataset-Downloader/1.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0

            with open(temporary_file, "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break

                    output.write(chunk)
                    downloaded += len(chunk)

                    if total_size:
                        percent = downloaded * 100 / total_size
                        logger.info(
                            "%s: %.1f%% downloaded",
                            filename,
                            percent,
                        )

        if downloaded == 0:
            raise RuntimeError(f"{filename} was downloaded empty.")

        os.replace(temporary_file, destination)

        logger.info(
            "Successfully downloaded %s (%.2f MB)",
            filename,
            downloaded / (1024 * 1024),
        )

    except Exception:
        if temporary_file.exists():
            temporary_file.unlink()

        raise


def main() -> None:
    """Download all canonical OrbitGuard datasets."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename in DATASETS:
        download_file(filename)

    logger.info("All OrbitGuard datasets downloaded successfully.")

    for filename in DATASETS:
        path = DATA_DIR / filename
        logger.info("%s: %.2f MB", filename, path.stat().st_size / (1024 * 1024))


if __name__ == "__main__":
    main()
