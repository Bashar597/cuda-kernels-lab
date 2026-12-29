"""Profile every kernel with Nsight Compute and write results/profile.csv.

Usage: python scripts/profile.py [results_dir]   (build first; needs ncu on PATH)
"""
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# CSV column -> Nsight Compute metric
METRICS = {
    "ms": "gpu__time_duration.sum",
    "dram_pct_of_peak": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_read_mb": "dram__bytes_read.sum",
    "dram_write_mb": "dram__bytes_write.sum",
    "sector_use_pct": "smsp__sass_average_data_bytes_per_sector_mem_global.pct",
    "active_warps_per_sm": "sm__warps_active.avg.per_cycle_active",
    "shared_loads_m": "smsp__sass_inst_executed_op_shared_ld.sum",
    "instructions_m": "smsp__inst_executed.sum",
    "issued_per_cycle": "smsp__issue_active.avg.per_cycle_active",
}
# Base units (ns, bytes, counts) to the units in the column names.
SCALE = {"ms": 1e-6, "dram_read_mb": 1e-6, "dram_write_mb": 1e-6, "shared_loads_m": 1e-6, "instructions_m": 1e-6}


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    # By default ncu locks the GPU to its base clock, which makes memory look
    # faster relative to the math than it is in the benchmarks.
    command = ["ncu", "--clock-control", "none", "--csv", "--print-units", "base",
               "--metrics", ",".join(METRICS.values()), str(ROOT / "build" / "profile_kernels")]
    run = subprocess.run(command, capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit(f"ncu failed:\n{run.stdout}\n{run.stderr}")

    lines = run.stdout.splitlines()
    names = [line.split(": ", 1)[1] for line in lines if line.startswith("kernel: ")]
    launches = {}  # launch id -> {metric: value}; ncu prints one line per launch and metric
    for row in csv.DictReader(line for line in lines if line.startswith('"')):
        if row["ID"].isdigit():
            launches.setdefault(int(row["ID"]), {})[row["Metric Name"]] = float(row["Metric Value"].replace(",", ""))
    if not names or len(names) != len(launches):
        sys.exit(f"expected {len(names)} profiled kernels, got {len(launches)}")

    path = out_dir / "profile.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["kernel", *METRICS])
        for name, launch in zip(names, (launches[i] for i in sorted(launches))):
            values = [launch[metric] * SCALE.get(col, 1) for col, metric in METRICS.items()]
            writer.writerow([name, *(f"{v:.4g}" for v in values)])
    print(path.read_text())


if __name__ == "__main__":
    main()
