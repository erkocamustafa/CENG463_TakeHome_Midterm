"""Download and extract both UCI datasets, then write SHA-256 checksums."""
import argparse
import hashlib
import io
import sys
import zipfile

import requests

import config


def sha256_of_file(path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_and_extract(name: str, url: str) -> None:
    """Download one zip archive and extract it into data/raw/<name>/."""
    target_directory = config.DATA_RAW / name
    target_directory.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(target_directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-existing", action="store_true")
    arguments = parser.parse_args()
    expected_files = {"coupon": [config.COUPON_CSV],
                      "superconductivity": [config.SUPERCON_TRAIN_CSV, config.SUPERCON_UNIQUE_CSV]}
    for name, url in config.DATASET_URLS.items():
        if arguments.skip_existing and all(path.exists() for path in expected_files[name]):
            continue
        try:
            download_and_extract(name, url)
        except Exception as error:
            print(f"Download failed for {name}: {error}\nDownload manually from {url} "
                  f"and extract it into {config.DATA_RAW / name}", file=sys.stderr)
            sys.exit(1)
    lines = []
    for name, paths in expected_files.items():
        for path in paths:
            if not path.exists():
                print(f"Missing expected file {path}", file=sys.stderr)
                sys.exit(1)
            lines.append(f"{sha256_of_file(path)}  {path.relative_to(config.PROJECT_ROOT).as_posix()}")
    (config.DATA_RAW / "CHECKSUMS.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
