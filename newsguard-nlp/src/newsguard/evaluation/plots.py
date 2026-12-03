"""Self-contained SVG report charts (no heavy plotting dependencies required)."""
import html
from pathlib import Path

import pandas as pd

from .metrics import reliability_bins


def _svg_doc(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="font-family:system-ui,Segoe UI,sans-serif;background:#fff">\n'
        f"{body}\n</svg>\n"
    )


def plot_calibration_svg(y, p, out_path) -> Path:
    """Write a reliability diagram comparing predicted confidence vs empirical fake rate."""
    bins = reliability_bins(y, p, bins=10)
    w, h, pad = 520, 420, 60
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    parts = [
        f'<text x="{w / 2}" y="28" text-anchor="middle" font-size="16" font-weight="600">Calibration Reliability Diagram</text>',
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="#fafafa" stroke="#d0d7de"/>',
        f'<line x1="{pad}" y1="{pad + plot_h}" x2="{pad + plot_w}" y2="{pad}" stroke="#8b949e" stroke-dasharray="5,5"/>',
        f'<text x="{w / 2}" y="{h - 14}" text-anchor="middle" font-size="12" fill="#444">Mean Predicted P(fake)</text>',
        f'<text x="18" y="{h / 2}" text-anchor="middle" font-size="12" fill="#444" transform="rotate(-90 18 {h / 2})">Empirical Fake Fraction</text>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = pad + tick * plot_w
        ty = pad + (1.0 - tick) * plot_h
        parts.append(f'<text x="{tx:.1f}" y="{pad + plot_h + 18}" text-anchor="middle" font-size="10" fill="#666">{tick:.2f}</text>')
        parts.append(f'<text x="{pad - 8}" y="{ty + 3:.1f}" text-anchor="end" font-size="10" fill="#666">{tick:.2f}</text>')

    pts = []
    for _, r in bins.iterrows():
        cx = pad + r["mean_confidence"] * plot_w
        cy = pad + (1.0 - r["empirical_rate"]) * plot_h
        pts.append(f"{cx:.1f},{cy:.1f}")
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#1f6feb"><title>n={int(r["count"])}</title></circle>')
    if len(pts) >= 2:
        parts.append(f'<polyline fill="none" stroke="#1f6feb" stroke-width="2" points="{" ".join(pts)}"/>')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_doc(w, h, "\n".join(parts)), encoding="utf-8")
    return out_path


def plot_robustness_svg(robustness_df: pd.DataFrame, out_path) -> Path:
    """Write a horizontal bar chart of F1 deltas under presentation perturbations."""
    df = robustness_df[robustness_df["perturbation"] != "clean"].reset_index(drop=True)
    w, row_h, top, left, right = 640, 34, 52, 180, 70
    h = top + max(len(df), 1) * row_h + 40
    bar_area = w - left - right
    max_abs = max(float(df["delta_f1"].abs().max()) if len(df) else 0.1, 0.05)
    zero_x = left + bar_area / 2

    parts = [
        f'<text x="{w / 2}" y="28" text-anchor="middle" font-size="16" font-weight="600">Perturbation Impact (Delta F1 vs Clean)</text>',
        f'<line x1="{zero_x:.1f}" y1="{top - 6}" x2="{zero_x:.1f}" y2="{h - 24}" stroke="#8b949e"/>',
    ]
    for i, r in df.iterrows():
        y = top + i * row_h
        val = float(r["delta_f1"])
        bw = (abs(val) / max_abs) * (bar_area / 2 - 10)
        bx = zero_x if val >= 0 else zero_x - bw
        color = "#2da44e" if val >= 0 else "#cf222e"
        label = html.escape(str(r["perturbation"]))
        parts.append(f'<text x="{left - 10}" y="{y + 18}" text-anchor="end" font-size="12" fill="#24292f">{label}</text>')
        parts.append(f'<rect x="{bx:.1f}" y="{y + 4}" width="{max(bw, 1.5):.1f}" height="20" rx="3" fill="{color}"/>')
        tx = bx + bw + 6 if val >= 0 else bx - 6
        anchor = "start" if val >= 0 else "end"
        parts.append(f'<text x="{tx:.1f}" y="{y + 18}" text-anchor="{anchor}" font-size="11" fill="#24292f">{val:+.3f}</text>')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_doc(w, h, "\n".join(parts)), encoding="utf-8")
    return out_path


def plot_ablation_svg(ablation_df: pd.DataFrame, out_path) -> Path:
    """Write a bar chart comparing ROC-AUC across the scrub x stylometry ablation grid."""
    w, h, left, top, bottom = 560, 360, 60, 50, 70
    plot_w, plot_h = w - left - 30, h - top - bottom
    n = max(len(ablation_df), 1)
    step = plot_w / n
    bw = step * 0.55

    parts = [
        f'<text x="{w / 2}" y="28" text-anchor="middle" font-size="16" font-weight="600">Ablation: Scrubbing x Stylometry (ROC-AUC)</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#8b949e"/>',
    ]
    for i, r in ablation_df.reset_index(drop=True).iterrows():
        auc = float(r["roc_auc"])
        bh = auc * plot_h
        bx = left + i * step + (step - bw) / 2
        by = top + plot_h - bh
        color = "#1f6feb" if r["scrub_artifacts"] else "#bf8700"
        lbl = f"scrub={'Y' if r['scrub_artifacts'] else 'N'}, style={'Y' if r['stylometry'] else 'N'}"
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>')
        parts.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="12" font-weight="600">{auc:.3f}</text>')
        parts.append(f'<text x="{bx + bw / 2:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-size="11" fill="#24292f">{lbl}</text>')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_doc(w, h, "\n".join(parts)), encoding="utf-8")
    return out_path
