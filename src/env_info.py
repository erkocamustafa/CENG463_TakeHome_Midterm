"""Write the hardware/software environment to results/environment.txt."""
import argparse
import importlib.metadata
import os
import platform
import subprocess
import sys

import psutil

import config

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "matplotlib", "joblib", "requests",
            "tabulate", "pytest"]


def cpu_model() -> str:
    """Return a readable CPU name on Windows, Linux or macOS."""
    try:
        if platform.system() == "Windows":
            output = subprocess.run(["powershell", "-NoProfile", "-Command",
                                     "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True)
            return output.stdout.strip() or platform.processor()
        if platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def gpu_model() -> str:
    """Return GPU names if detectable (GPU is not used by any experiment)."""
    try:
        if platform.system() == "Windows":
            output = subprocess.run(["powershell", "-NoProfile", "-Command",
                                     "(Get-CimInstance Win32_VideoController).Name"], capture_output=True, text=True)
            return ", ".join(output.stdout.split("\n")).strip(", \n") or "unknown"
    except Exception:
        pass
    return "unknown"


def git_commit() -> str:
    """Return the current git commit hash or a note that the folder is not a repository."""
    try:
        output = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.PROJECT_ROOT, capture_output=True, text=True)
        return output.stdout.strip() if output.returncode == 0 else "not a git repository"
    except FileNotFoundError:
        return "git not installed"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    lines = [
        f"OS: {platform.platform()}",
        f"CPU: {cpu_model()}",
        f"Physical cores: {psutil.cpu_count(logical=False)}, logical cores: {os.cpu_count()}",
        f"RAM: {psutil.virtual_memory().total / 2**30:.1f} GiB",
        f"GPU (not used): {gpu_model()}",
        f"Python: {sys.version.split()[0]}",
    ]
    for package in PACKAGES:
        try:
            lines.append(f"{package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{package}: not installed")
    lines.append(f"Git commit: {git_commit()}")
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
