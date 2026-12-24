"""Turn results/*.csv into charts and a summary table.

Usage: python scripts/plot_results.py [results_dir]
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"

SGEMM_LABELS = {
    "cublas": "cuBLAS",
    "v1_naive": "v1 naive",
    "v2_coalesced": "v2 coalesced",
    "v3_smem": "v3 shared-memory tiles",
    "v4a_reg1d": "v4a register tiles, 1D",
}
ROW_LABELS = {
    "softmax_v1_three_pass": ("softmax v1, three-pass", BLUE),
    "softmax_v2_online": ("softmax v2, online", ORANGE),
    "layernorm_v1_welford": ("LayerNorm, Welford", AQUA),
}


def sgemm_label(name):
    if name.startswith("v4b_"):
        block, patch = name[len("v4b_"):].split("_")
        return f"v4b 2D, block {block[1:]}, patch {patch[1:]}"
    return SGEMM_LABELS[name]


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            if key != "kernel":
                row[key] = float(value)
    return rows


def style(ax, title, subtitle):
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def best_v4b(rows):
    """The fastest v4b tile setting at the largest size."""
    top = max(r["size"] for r in rows)
    return max((r for r in rows if r["size"] == top and r["kernel"].startswith("v4b_")), key=lambda r: r["gflops"])


def plot_sgemm_lines(rows, out):
    sizes = sorted({int(r["size"]) for r in rows})
    best = best_v4b(rows)["kernel"]
    series = [
        ("cublas", "cuBLAS", INK),
        (best, "v4b register tiles, 2D", MAGENTA),
        ("v4a_reg1d", "v4a register tiles, 1D", YELLOW),
        ("v3_smem", "v3 shared-memory tiles", AQUA),
        ("v2_coalesced", "v2 coalesced", ORANGE),
        ("v1_naive", "v1 naive", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, label, color in series:
        by_size = {int(r["size"]): r["gflops"] for r in rows if r["kernel"] == name}
        ax.plot(range(len(sizes)), [by_size[n] for n in sizes], color=color, lw=2, marker="o", ms=7,
                mec="white", mew=1.5, ls="--" if name == "cublas" else "-", label=label)
    ax.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
    ax.set_xlabel("Matrix size N (N x N times N x N)", color=MUTED)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    style(ax, "Matrix multiply throughput", "GFLOPS, FP32, median of 20 runs. Higher is better.")
    ax.legend(frameon=False, labelcolor=INK, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out)


def plot_sgemm_percent(rows, out):
    top = max(r["size"] for r in rows)
    bars = [r for r in rows if r["size"] == top and r["kernel"] != "cublas"]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(bars) + 1.2))
    ax.barh([sgemm_label(r["kernel"]) for r in bars], [r["pct_of_cublas"] for r in bars], color=BLUE, height=0.6)
    for i, r in enumerate(bars):
        ax.text(r["pct_of_cublas"] + 1, i, f"{r['pct_of_cublas']:.1f}%", va="center", color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(100, 1.1 * max(r["pct_of_cublas"] for r in bars)))
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="x", color=GRID, lw=0.8)
    style(ax, f"Share of cuBLAS speed at N = {int(top):,}", "100% would match NVIDIA's own library.")
    save(fig, out)


def plot_row_kernels(rows, out):
    cols = sorted({int(r["cols"]) for r in rows if r["kernel"] != "gpu_memcpy"})
    copy = next(r["gb_per_s"] for r in rows if r["kernel"] == "gpu_memcpy")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, (label, color) in ROW_LABELS.items():
        by_cols = {int(r["cols"]): r["gb_per_s"] for r in rows if r["kernel"] == name}
        ax.plot(range(len(cols)), [by_cols[c] for c in cols], color=color, lw=2, marker="o", ms=7, mec="white",
                mew=1.5, label=label)
    ax.axhline(copy, color=INK, lw=1.5, ls="--", label="plain GPU copy")
    ax.set_xticks(range(len(cols)), [f"{c:,}" for c in cols])
    ax.set_xlabel("Row length", color=MUTED)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    style(ax, "Softmax and LayerNorm bandwidth", "GB/s, input read once plus output written once. Higher is better.")
    ax.legend(frameon=False, labelcolor=INK, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out)


def write_summary(sgemm, row, out):
    sizes = sorted({int(r["size"]) for r in sgemm})
    names = list(dict.fromkeys(r["kernel"] for r in sgemm))
    lines = ["# Results", "", "Generated by `scripts/plot_results.py` from the CSV files in this folder.", "",
             "## Matrix multiply, GFLOPS (share of cuBLAS)", "",
             "| Version | " + " | ".join(f"N={n}" for n in sizes) + " |", "|---" * (len(sizes) + 1) + "|"]
    for name in names:
        cells = [next(r for r in sgemm if r["kernel"] == name and r["size"] == n) for n in sizes]
        lines.append(f"| {sgemm_label(name)} | " +
                     " | ".join(f"{c['gflops']:,.0f} ({c['pct_of_cublas']:.1f}%)" for c in cells) + " |")
    copy = next(r for r in row if r["kernel"] == "gpu_memcpy")
    lengths = sorted({int(r["cols"]) for r in row if r is not copy})
    lines += ["", "## Softmax and LayerNorm, GB/s (share of the 320 GB/s peak)", "",
              f"A plain copy on the same GPU reached {copy['gb_per_s']:.0f} GB/s ({copy['pct_of_peak']:.0f}%).", "",
              "| Kernel | " + " | ".join(f"row length {n}" for n in lengths) + " |", "|---" * (len(lengths) + 1) + "|"]
    for name, (label, _) in ROW_LABELS.items():
        cells = [next(r for r in row if r["kernel"] == name and r["cols"] == n) for n in lengths]
        lines.append(f"| {label} | " + " | ".join(f"{c['gb_per_s']:.0f} ({c['pct_of_peak']:.0f}%)" for c in cells) + " |")
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out)


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    sgemm = read_csv(folder / "sgemm.csv")
    row = read_csv(folder / "row_kernels.csv")
    plot_sgemm_lines(sgemm, folder / "sgemm_gflops.png")
    plot_sgemm_percent(sgemm, folder / "sgemm_percent_of_cublas.png")
    plot_row_kernels(row, folder / "row_kernels_bandwidth.png")
    write_summary(sgemm, row, folder / "SUMMARY.md")


if __name__ == "__main__":
    main()
