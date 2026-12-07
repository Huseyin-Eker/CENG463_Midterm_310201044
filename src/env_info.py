"""Write pinned top-level requirements and a hardware/software summary for the report."""
import os
import platform
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["numpy", "pandas", "scikit-learn", "matplotlib", "seaborn", "imbalanced-learn", "jupyter"]

# 1) Pinned top-level requirements
(ROOT / "requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in PACKAGES))

# 2) Hardware / software summary
def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"

ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
lines = [
    f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
    f"OS: {platform.platform()}",
    f"CPU: {cpu_name()} ({os.cpu_count()} logical cores)",
    f"RAM: {ram_gb:.1f} GB",
    f"Python: {sys.version.split()[0]}",
    *[f"{p}: {version(p)}" for p in PACKAGES],
    "Random seed: 42 (src/common.py: SEED)",
]
out = ROOT / "results" / "environment.txt"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nWrote {ROOT / 'requirements.txt'} and {out}")