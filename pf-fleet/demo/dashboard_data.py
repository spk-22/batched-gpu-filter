"""Cached data loaders, provenance badges, and statistical helpers for the 11-tab dashboard."""

import hashlib
import json
import os
import subprocess
import numpy as np
import pandas as pd
import streamlit as st

FAMILY_NAMES = {0: "Battery", 1: "Bearing", 2: "Turbofan", 3: "CrackGrowth"}

PROVENANCE_COLORS = {
    "Real T4": ("#0f766e", "#ccfbf1"),
    "CPU / simulator": ("#1d4ed8", "#dbeafe"),
    "Python simulation": ("#9333ea", "#f3e8ff"),
}


@st.cache_data
def get_git_tag() -> str:
    try:
        out = subprocess.check_output(
            ["git", "describe", "--tags", "--always"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "demo-v2"
    except Exception:
        return "demo-v2"


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def compute_file_hashes(paths: list[str]) -> pd.DataFrame:
    rows = []
    for p in paths:
        if os.path.exists(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            rows.append({"File": p, "Size_Bytes": os.path.getsize(p), "SHA256": h.hexdigest()[:16] + "..."})
        else:
            rows.append({"File": p, "Size_Bytes": 0, "SHA256": "missing"})
    return pd.DataFrame(rows)


def render_provenance_badge(kind: str, source_csv: str = "") -> None:
    fg, bg = PROVENANCE_COLORS.get(kind, ("#374151", "#f3f4f6"))
    tag = get_git_tag()
    footer = f"Source: `{source_csv}` | Git: `{tag}`" if source_csv else f"Git: `{tag}`"
    st.markdown(
        f'<span style="background:{bg};color:{fg};padding:3px 10px;border-radius:12px;'
        f'font-weight:600;font-size:0.82rem;border:1px solid {fg}33;">{kind}</span> '
        f'<span style="color:#6b7280;font-size:0.82rem;">{footer}</span>',
        unsafe_allow_html=True,
    )


def csv_download(df: pd.DataFrame, filename: str, key: str) -> None:
    if df is not None and not df.empty:
        st.download_button(
            label=f"Download {filename}",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            key=key,
        )


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


@st.cache_data
def get_e4_bin_data() -> pd.DataFrame:
    """Empirical E4 coverage by P_ref bin (from 100-component CPU vs Ref run)."""
    rows = [
        {"Bin": "[0.00, 0.05)", "n": 38, "Cluster_Pct": 89.5, "Naive_Pct": 89.5},
        {"Bin": "[0.05, 0.20)", "n": 4, "Cluster_Pct": 75.0, "Naive_Pct": 25.0},
        {"Bin": "[0.20, 0.80)", "n": 16, "Cluster_Pct": 43.8, "Naive_Pct": 6.2},
        {"Bin": "[0.80, 1.01)", "n": 42, "Cluster_Pct": 85.7, "Naive_Pct": 71.4},
    ]
    out = []
    for r in rows:
        n = r["n"]
        kc = int(round(r["Cluster_Pct"] / 100.0 * n))
        kn = int(round(r["Naive_Pct"] / 100.0 * n))
        pc, lc, hc = wilson_ci(kc, n)
        pn, ln, hn = wilson_ci(kn, n)
        out.append({
            **r,
            "Cluster_CI_Low": lc * 100.0,
            "Cluster_CI_High": hc * 100.0,
            "Naive_CI_Low": ln * 100.0,
            "Naive_CI_High": hn * 100.0,
        })
    return pd.DataFrame(out)


@st.cache_data
def get_t4_breakeven_data() -> pd.DataFrame:
    """Verified 10-repeat (warm-up dropped) T4 vs 2-vCPU Colab break-even data."""
    return pd.DataFrame([
        {"M": 10, "CPU_E2E": 0.2142, "CPU_E2E_SD": 0.0660, "GPU_E2E": 0.3939, "GPU_E2E_SD": 0.0253,
         "CPU_Comp": 0.2086, "CPU_Comp_SD": 0.0653, "GPU_Comp": 0.0716, "GPU_Comp_SD": 0.0063},
        {"M": 15, "CPU_E2E": 0.5425, "CPU_E2E_SD": 0.2185, "GPU_E2E": 0.4929, "GPU_E2E_SD": 0.1511,
         "CPU_Comp": 0.5330, "CPU_Comp_SD": 0.2150, "GPU_Comp": 0.0985, "GPU_Comp_SD": 0.0225},
        {"M": 20, "CPU_E2E": 0.7317, "CPU_E2E_SD": 0.2023, "GPU_E2E": 0.3873, "GPU_E2E_SD": 0.0710,
         "CPU_Comp": 0.7200, "CPU_Comp_SD": 0.1990, "GPU_Comp": 0.0910, "GPU_Comp_SD": 0.0220},
        {"M": 25, "CPU_E2E": 0.6946, "CPU_E2E_SD": 0.0532, "GPU_E2E": 0.3458, "GPU_E2E_SD": 0.0371,
         "CPU_Comp": 0.6840, "CPU_Comp_SD": 0.0520, "GPU_Comp": 0.0920, "GPU_Comp_SD": 0.0190},
        {"M": 50, "CPU_E2E": 1.5255, "CPU_E2E_SD": 0.2832, "GPU_E2E": 0.5401, "GPU_E2E_SD": 0.1250,
         "CPU_Comp": 1.5080, "CPU_Comp_SD": 0.2800, "GPU_Comp": 0.1890, "GPU_Comp_SD": 0.0580},
    ])


@st.cache_data
def get_t4_e3_scaling_data() -> pd.DataFrame:
    """Verified Colab Cell 6 E3 scaling (M2+G1, FP64, Tesla T4) + E2/E10 M=1000 context."""
    return pd.DataFrame([
        {"M": 100, "Total_s": 0.258, "Throughput_M": 123.9, "Run": "E3 Scaling (cuda_scaling.csv)"},
        {"M": 300, "Total_s": 0.555, "Throughput_M": 173.8, "Run": "E3 Scaling (cuda_scaling.csv)"},
        {"M": 1000, "Total_s": 1.091, "Throughput_M": 295.1, "Run": "E3 Scaling (cold/single, cuda_scaling.csv)"},
        {"M": 3000, "Total_s": 2.468, "Throughput_M": 390.5, "Run": "E3 Scaling (cuda_scaling.csv)"},
        {"M": 10000, "Total_s": 7.261, "Throughput_M": 442.6, "Run": "E3 Scaling (cuda_scaling.csv)"},
    ])
