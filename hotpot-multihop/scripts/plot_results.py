"""[M5 – Vinh] Vẽ đồ thị cho báo cáo từ các bảng CSV đã có (không chạy lại truy xuất).

Cần thêm matplotlib: uv sync --extra plot
Hình ghi vào paths.figures_dir (docs/hinh/):
  hieu_qua_do_tre.png  nDCG@10 theo độ trễ p50 (thang log) + đường bao các cấu hình đáng dùng
  loai_cau.png         tỉ lệ đủ 2 đoạn vàng trong top-10, bridge so với comparison
  do_phu_hop.png       độ phủ hop 1 và hop 2 theo k
  bm25_k1_b.png        bề mặt dò tham số BM25 (số liệu của M2)
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

from hmr.common.config import Config, load_config
from hmr.common.log import setup_logging
from hmr.eval.ablation import read_csv

logger = logging.getLogger("plot_results")

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]  # một sắc xanh, nhạt -> đậm
FAMILY_LABELS = {"sparse": "Thưa (TF-IDF, BM25)", "dense": "Dày, lai, rerank", "multihop": "Đa bước"}

Point = tuple[str, float, float]  # (nhãn, độ trễ, hiệu quả)


def pareto(points: Sequence[Point]) -> list[Point]:
    """Các điểm không bị lấn át: không có điểm nào vừa nhanh hơn vừa tốt hơn."""
    front: list[Point] = []
    for p in sorted(points, key=lambda p: (p[1], -p[2])):
        if not front or p[2] > front[-1][2]:
            front.append(p)
    return front


def family(cfg: Config, config: str) -> str:
    """Họ phương pháp của một cấu hình (quyết định màu)."""
    kind = str(cfg["retrievers"][config]["type"])
    if kind.startswith("multihop"):
        return "multihop"
    return "sparse" if kind in ("bm25", "tfidf") else "dense"


def style(ax: Axes, grid: str) -> None:
    """Khung tối giản: chỉ giữ lưới mảnh theo trục giá trị."""
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=MUTED, length=0)


def title(ax: Axes, text: str) -> None:
    """Tiêu đề căn trái."""
    ax.set_title(text, loc="left", color=INK, fontsize=11, fontweight="bold", pad=12)


def save(fig: Any, path: Path, dpi: int) -> None:
    """Ghi PNG và đóng hình."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Đã ghi %s", path)


def plot_tradeoff(cfg: Config, rows: Sequence[Mapping[str, str]], out: Path) -> None:
    """Mỗi cấu hình một điểm; nhãn đặt so le để không đè nhau."""
    pcfg = cfg["plots"]
    rows = [r for r in rows if r["config"] not in pcfg["tradeoff_hide"]]
    points = [(r["config"], float(r["latency_ms_p50"]), float(r["nDCG@10"])) for r in rows]
    labels = {r["config"]: r["label"] for r in rows}
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    front = pareto(points)
    ax.plot([p[1] for p in front], [p[2] for p in front], color=MUTED, linewidth=1.2, zorder=1)
    families = {}
    for name, x, y in points:
        fam = family(cfg, name)
        handle = ax.scatter(x, y, s=70, color=pcfg["colors"][fam], edgecolors="white", linewidths=1.5, zorder=3)
        families.setdefault(fam, handle)
    offsets = pcfg.get("label_offsets") or {}
    for name, x, y in points:
        dx, dy, ha = offsets.get(name, [9, 0, "left"])
        ax.annotate(labels[name], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    low, high = min(p[1] for p in points), max(p[1] for p in points)
    ax.set_xlim(low / 1.6, high * 2.6)
    ax.set_xlabel("Độ trễ trung vị mỗi câu (ms, thang log). Đường nối: các cấu hình không bị cấu hình nào vừa nhanh hơn vừa tốt hơn", color=MUTED, fontsize=9)
    ax.set_ylabel("nDCG@10", color=MUTED)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    style(ax, "both")
    title(ax, "Đánh đổi hiệu quả và độ trễ (dev, 7405 câu)")
    order = [f for f in FAMILY_LABELS if f in families]
    ax.legend([families[f] for f in order], [FAMILY_LABELS[f] for f in order], frameon=False, loc="lower right", fontsize=9)
    save(fig, out / "hieu_qua_do_tre.png", int(pcfg["dpi"]))


def plot_by_type(cfg: Config, rows: Sequence[Mapping[str, str]], out: Path) -> None:
    """Thanh ngang ghép đôi: bridge và comparison."""
    pcfg = cfg["plots"]
    groups = {"bridge": ("Bridge", pcfg["colors"]["sparse"]), "comparison": ("Comparison", pcfg["colors"]["dense"])}
    labels = list(dict.fromkeys(r["label"] for r in rows))
    height = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 0.75 * len(labels) + 1.4))
    for j, (group, (name, color)) in enumerate(groups.items()):
        values = [next(float(r["AllGold@10"]) for r in rows if r["label"] == lab and r["group"] == group) for lab in labels]
        ys = [i + (j - 0.5) * (height + 0.03) for i in range(len(labels))]
        ax.barh(ys, values, height=height, color=color, label=name)
        for y, v in zip(ys, values):
            ax.text(v + 0.008, y, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(labels)), labels, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Tỉ lệ câu có đủ 2 đoạn vàng trong top-10", color=MUTED)
    style(ax, "x")
    title(ax, "Câu bridge là chỗ khó còn lại")
    ax.legend(frameon=False, fontsize=9, ncols=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    save(fig, out / "loai_cau.png", int(pcfg["dpi"]))


def plot_hop_coverage(cfg: Config, rows: Sequence[Mapping[str, str]], out: Path) -> None:
    """Một khung mỗi hệ thống, cùng trục tung; hai đường hop 1 / hop 2."""
    pcfg = cfg["plots"]
    systems = [s for s in pcfg["curve_systems"] if any(r["config"] == s for r in rows)]
    if not systems:
        logger.warning("Không có hệ thống nào trong plots.curve_systems đã chạy — bỏ qua do_phu_hop.png")
        return
    fig, axes = plt.subplots(1, len(systems), figsize=(3.4 * len(systems) + 0.6, 3.7), sharey=True, squeeze=False)
    for ax, system in zip(axes[0], systems):
        sel = [r for r in rows if r["config"] == system]
        ks = [int(r["k"]) for r in sel]
        for col, name, color in (("Hop1", "Hop 1", pcfg["colors"]["sparse"]), ("Hop2", "Hop 2", pcfg["colors"]["dense"])):
            ys = [float(r[col]) for r in sel]
            ax.plot(ks, ys, color=color, linewidth=2, marker="o", markersize=4, label=name)
            ax.annotate(f"{ys[-1]:.2f}", (ks[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.minorticks_off()
        ax.set_xlim(0.9, 190)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("k", color=MUTED)
        ax.set_title(sel[0]["label"], loc="left", fontsize=9.5, color=INK)
        style(ax, "y")
    axes[0][0].set_ylabel("Tỉ lệ câu bridge có đoạn trong top-k", color=MUTED)
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Đoạn hop 2 khó lấy hơn đoạn hop 1 ở mọi cấu hình một lượt", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, out / "do_phu_hop.png", int(pcfg["dpi"]))


def plot_bm25_grid(cfg: Config, rows: Sequence[Mapping[str, str]], out: Path) -> None:
    """Heatmap R@100 theo k1 × b trên train."""
    k1s = sorted({float(r["k1"]) for r in rows})
    bs = sorted({float(r["b"]) for r in rows})
    value = {(float(r["k1"]), float(r["b"])): float(r["R@100"]) for r in rows}
    grid = [[value[k1, b] for b in bs] for k1 in k1s]
    best = max(value, key=lambda key: value[key])
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    image = ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("seq", SEQUENTIAL), aspect="auto", origin="lower")
    ax.set_xticks(range(len(bs)), [f"{b:g}" for b in bs])
    ax.set_yticks(range(len(k1s)), [f"{k:g}" for k in k1s])
    ax.set_xticks([i - 0.5 for i in range(1, len(bs))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(k1s))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    for (k1, b), name in ((best, "tốt nhất"), ((1.2, 0.75), "mặc định")):
        if (k1, b) in value:
            lum = (value[k1, b] - min(value.values())) / (max(value.values()) - min(value.values()))
            ax.text(bs.index(b), k1s.index(k1), f"{value[k1, b]:.3f}\n{name}", ha="center", va="center", fontsize=7.5,
                    color="white" if lum > 0.45 else INK)
    ax.set_xlabel("b", color=MUTED)
    ax.set_ylabel("k1", color=MUTED)
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    title(ax, "BM25: Recall@100 theo k1 và b (train, 5000 câu)")
    save(fig, out / "bm25_k1_b.png", int(cfg["plots"]["dpi"]))


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config_file)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # máy không có Segoe UI thì dùng DejaVu
    eval_dir = Path(cfg["paths"]["eval_dir"])
    out = Path(cfg["paths"]["figures_dir"])
    axes = {s["config"]: s["axes"] for s in cfg["ablation"]["systems"]}
    results = [r for r in read_csv(eval_dir / "ket_qua.csv") if r["status"] == "ok"]
    plot_tradeoff(cfg, [r for r in results if r["group"] == "all"], out)
    plot_by_type(cfg, [r for r in results if r["group"] != "all" and 1 in axes[r["config"]]], out)
    plot_hop_coverage(cfg, read_csv(eval_dir / "do_phu_theo_k.csv"), out)
    grid = Path(cfg["paths"]["sparse_dir"]) / "bm25_grid.csv"
    if grid.exists():
        plot_bm25_grid(cfg, read_csv(grid), out)


if __name__ == "__main__":
    main()
