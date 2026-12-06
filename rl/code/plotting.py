"""학습 곡선을 outputs/ 폴더에 PNG로 저장하는 도우미."""

from pathlib import Path

import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def moving_average(values, window: int) -> np.ndarray:
    """최근 window개 값의 평균. 들쭉날쭉한 학습 곡선을 읽기 쉽게 만든다."""
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def save_plot(curves: dict, title: str, xlabel: str, ylabel: str, filename: str,
              window: int = 1, ylim: tuple | None = None):
    """curves = {"범례 이름": 값 목록, ...} 을 한 그래프에 그려 저장한다.

    window: 이동 평균 크기, ylim: y축 범위 (None이면 자동)
    폰트 문제를 피하려고 그래프 안의 글자는 영어로 쓴다.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # 화면 없이 파일로만 저장
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib이 없어서 그래프 저장을 건너뜁니다)")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, values in curves.items():
        smoothed = moving_average(values, window)
        offset = len(values) - len(smoothed)  # 이동 평균 때문에 줄어든 앞부분만큼 x를 민다
        ax.plot(np.arange(offset, len(values)) + 1, smoothed, label=label)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"그래프 저장: {path}")
