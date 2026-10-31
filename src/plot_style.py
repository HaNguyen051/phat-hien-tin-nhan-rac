"""Kiểu vẽ biểu đồ dùng chung để mọi hình trong báo cáo đồng bộ màu sắc, font chữ."""
import matplotlib

matplotlib.use("Agg")  # vẽ ra file ảnh, không cần mở cửa sổ
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import FIGURES_DIR

# Màu theo nhãn: ham xanh dương, spam cam
LABEL_COLORS = {"ham": "#2a78d6", "spam": "#eb6834"}

# Màu cố định cho từng mô hình (không đổi giữa các hình)
MODEL_COLORS = {
    "naive_bayes": "#2a78d6",
    "svm": "#eb6834",
    "lstm": "#1baf7a",
    "distilbert": "#eda100",
}

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"

# Thang màu xanh nhạt -> đậm cho ma trận nhầm lẫn
BLUE_CMAP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281"]
)


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
    })


def save_fig(fig, filename):
    """Lưu hình vào reports/figures/ và đóng hình để giải phóng bộ nhớ."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Đã lưu hình: {path.relative_to(FIGURES_DIR.parent.parent)}")
    return path
