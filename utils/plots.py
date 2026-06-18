import re
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_TWO_UP_LATEX_WIDTH = 3.35
_MIN_FIGURE_HEIGHT = 2.4
_CURVE_FIGURE_HEIGHT = 2.6
_ROW_HEIGHT = 0.32
_TOP_ROW_PADDING = 1.5
_AE_DISPLAY_NAMES = {
    "vae": "Variational Autoencoder",
    "context_vae": "Context VAE",
    "transformer": "Transformer",
    "kl_sparse": "KL Sparse Autoencoder",
    "sparse": "L1 Sparse Autoencoder",
    "fc": "Fully Connected Autoencoder",
    "denoising": "Denoising Autoencoder",
}
_ATTACK_DISPLAY_NAMES = {
    "Benign": "Benign",
    "Bruteforce": "Bruteforce",
    "Bot": "Bot",
    "DDoS": "DDoS",
    "DoS": "DoS",
    "Infiltration": "Infiltration",
    "Web Attacks": "Web Attacks",
    "Brute_Force_-Web": "Web Brute Force",
    "Brute_Force_-XSS": "XSS Brute Force",
    "DDOS_attack-HOIC": "DDoS HOIC",
    "DDOS_attack-LOIC-UDP": "DDoS LOIC UDP",
    "DDoS_attacks-LOIC-HTTP": "DDoS LOIC HTTP",
    "DoS_attacks-GoldenEye": "DoS GoldenEye",
    "DoS_attacks-Hulk": "DoS Hulk",
    "DoS_attacks-SlowHTTPTest": "DoS Slow HTTP Test",
    "DoS_attacks-Slowloris": "DoS Slowloris",
    "FTP-BruteForce": "FTP Brute Force",
    "Infilteration": "Infiltration",
    "SQL_Injection": "SQL Injection",
    "SSH-Bruteforce": "SSH Brute Force",
}
_NF_CSE_CIC_IDS2018_V3_ATTACK_CATEGORY_NAMES = {
    "ftp-bruteforce": "Bruteforce",
    "ssh-bruteforce": "Bruteforce",
    "bot": "Bot",
    "dos_attacks-goldeneye": "DoS",
    "dos_attacks-hulk": "DoS",
    "dos_attacks-slowhttptest": "DoS",
    "dos_attacks-slowloris": "DoS",
    "ddos_attack-hoic": "DDoS",
    "ddos_attack-loic-udp": "DDoS",
    "ddos_attacks-loic-http": "DDoS",
    "infilteration": "Infiltration",
    "brute_force_-web": "Web Attacks",
    "brute_force_-xss": "Web Attacks",
    "sql_injection": "Web Attacks",
}
_NF_CSE_CIC_IDS2018_V3_ATTACK_GROUP_ORDER = {
    "Bruteforce": 0,
    "Bot": 1,
    "DoS": 2,
    "DDoS": 3,
    "Infiltration": 4,
    "Web Attacks": 5,
}


def plot_attack_score_distributions(
    errors,
    labels,
    attack_ids,
    attack_type_names,
    threshold,
    *,
    output_dir=Path("figures") / "attack_scores",
    dataset_name=None,
    run_name=None,
    ae_type=None,
    seed=None,
    figure_width=_TWO_UP_LATEX_WIDTH,
    dpi=300,
):
    error_values = np.asarray(errors.detach().cpu().numpy(), dtype=float)
    label_values = np.asarray(labels.detach().cpu().numpy(), dtype=int)
    attack_id_values = np.asarray(attack_ids.detach().cpu().numpy(), dtype=int)

    if not (len(error_values) == len(label_values) == len(attack_id_values)):
        raise ValueError(
            "errors, labels, and attack_ids must contain the same number of entries"
        )

    benign_mask = label_values == 0
    if not benign_mask.any():
        raise ValueError("At least one benign sample is required to generate plots")

    threshold_value = float(threshold)
    positive_errors = error_values[error_values > 0]
    min_positive = float(positive_errors.min()) if positive_errors.size > 0 else 1e-12
    max_positive = float(error_values.max()) if error_values.size > 0 else min_positive
    max_positive = max(max_positive, min_positive * 10)
    plot_threshold_value = max(threshold_value, min_positive)

    plot_error_values = np.clip(error_values, min_positive, None)
    benign_raw_scores = error_values[benign_mask]
    benign_scores = plot_error_values[benign_mask]
    benign_tnr = float(np.mean(benign_raw_scores <= threshold_value))
    destination_dir = Path(output_dir) / _slugify(ae_type or "autoencoder")
    destination_dir.mkdir(parents=True, exist_ok=True)
    attack_series = _build_attack_series(
        attack_type_names,
        attack_id_values,
        label_values,
        error_values,
        plot_error_values,
        threshold_value,
        dataset_name=dataset_name,
    )

    ordered_names = [
        "Benign",
        * _ordered_group_attack_names(
            list(attack_series.keys()), attack_series, dataset_name=dataset_name
        ),
    ]
    figure_height = max(_MIN_FIGURE_HEIGHT, _ROW_HEIGHT * len(ordered_names) + 0.45)
    fig, ax = plt.subplots(
        figsize=(figure_width, figure_height), dpi=dpi, constrained_layout=True
    )

    rng = np.random.default_rng(154)
    positions = np.arange(len(ordered_names))
    ytick_labels = []
    default_colors = cycle(
        plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    )

    for idx, attack_name in enumerate(ordered_names):
        color = next(default_colors)
        if attack_name == "Benign":
            values = benign_scores
            rate_label = f"TNR {benign_tnr:.2f}"
        else:
            values = attack_series[attack_name]["scores"]
            rate_label = f"DR {attack_series[attack_name]['detection_rate']:.2f}"

        boxplot = ax.boxplot(
            values,
            positions=[idx],
            vert=False,
            widths=0.48,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
            medianprops={"color": "#111111", "linewidth": 1.8, "alpha": 0.98},
            whiskerprops={"linewidth": 0.9},
            capprops={"linewidth": 0.9},
            boxprops={
                "facecolor": color,
                "edgecolor": color,
                "linewidth": 0.8,
                "alpha": 0.22,
            },
        )
        for element in ["boxes", "whiskers", "caps", "medians"]:
            for artist in boxplot[element]:
                artist.set_zorder(2)

        sample, marker_size, alpha = _point_sample(values, rng)
        x_points, y_points = _visible_log_jitter(sample, idx, rng)
        ax.scatter(
            x_points,
            y_points,
            s=marker_size,
            color=color,
            alpha=alpha,
            edgecolors="none",
            linewidths=0.0,
            rasterized=True,
            zorder=3,
        )

        ytick_labels.append(
            f"{_format_attack_display_name(attack_name)} ({rate_label})"
        )

    ax.axvline(
        plot_threshold_value,
        linestyle="--",
        linewidth=1.2,
    )
    ax.text(
        plot_threshold_value,
        -_TOP_ROW_PADDING * 0.55,
        f"threshold ({threshold_value:.3e})",
        ha="center",
        va="center",
        fontsize=7,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(ytick_labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_ylim(len(ordered_names) - 0.5, -_TOP_ROW_PADDING)
    ax.set_title(
        _format_autoencoder_display_name(ae_type),
        fontsize=9,
        pad=6,
    )
    ax.set_xlabel("Anomaly Score", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(
        left=min_positive, right=max(max_positive * 1.35, plot_threshold_value * 15)
    )
    ax.grid(axis="x", which="major", alpha=0.25, linewidth=0.7)
    ax.grid(axis="x", which="minor", alpha=0.12, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=7)
    ax.tick_params(axis="y", length=0)

    output_path = destination_dir / "_".join(
        part
        for part in [
            _slugify(dataset_name or "dataset"),
            _format_seed_filename_part(seed, run_name),
            "all_attack_types_anomaly_scores.png",
        ]
        if part
    )
    _save_figure(fig, output_path)
    plt.close(fig)
    return [output_path]


def plot_precision_recall_auc_curve(
    precision,
    recall,
    pr_auc,
    *,
    output_dir=Path("figures") / "curves",
    dataset_name=None,
    run_name=None,
    ae_type=None,
    seed=None,
    figure_width=_TWO_UP_LATEX_WIDTH,
    dpi=300,
):
    precision_values = np.asarray(precision, dtype=float)
    recall_values = np.asarray(recall, dtype=float)
    if precision_values.shape != recall_values.shape:
        raise ValueError("precision and recall must have the same shape")
    if precision_values.size < 2:
        raise ValueError("precision and recall must contain at least two points")

    order = np.argsort(recall_values)
    recall_values = recall_values[order]
    precision_values = precision_values[order]

    destination_dir = Path(output_dir) / _slugify(ae_type or "autoencoder")
    destination_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(figure_width, _CURVE_FIGURE_HEIGHT),
        dpi=dpi,
        constrained_layout=True,
    )
    curve_color = "#0f766e"
    fill_color = "#99f6e4"

    ax.plot(recall_values, precision_values, color=curve_color, linewidth=1.8)
    ax.fill_between(
        recall_values,
        precision_values,
        0.0,
        color=fill_color,
        alpha=0.45,
    )
    ax.text(
        0.98,
        0.04,
        f"PR-AUC = {float(pr_auc):.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9},
    )
    ax.set_title(_format_autoencoder_display_name(ae_type), fontsize=9, pad=6)
    ax.set_xlabel("Recall", fontsize=8)
    ax.set_ylabel("Precision", fontsize=8)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7)

    output_path = destination_dir / "_".join(
        part
        for part in [
            _slugify(dataset_name or "dataset"),
            _format_seed_filename_part(seed, run_name),
            "precision_recall_auc.png",
        ]
        if part
    )
    _save_figure(fig, output_path)
    plt.close(fig)
    return output_path


def _ordered_group_attack_names(group_attack_names, attack_series, dataset_name=None):
    normalized_dataset_name = str(dataset_name or "").strip().lower()
    if normalized_dataset_name.startswith("nf-cse-cic-ids2018-v3"):
        return sorted(
            group_attack_names,
            key=lambda attack_name: (
                _nf_cse_cic_ids2018_v3_attack_group_rank(attack_name),
                attack_series[attack_name]["detection_rate"],
                -len(attack_series[attack_name]["scores"]),
                attack_name,
            ),
        )

    return sorted(
        group_attack_names,
        key=lambda attack_name: (
            attack_series[attack_name]["detection_rate"],
            -len(attack_series[attack_name]["scores"]),
        ),
    )


def _nf_cse_cic_ids2018_v3_attack_group_rank(attack_name):
    return _NF_CSE_CIC_IDS2018_V3_ATTACK_GROUP_ORDER.get(
        str(attack_name).strip(),
        len(_NF_CSE_CIC_IDS2018_V3_ATTACK_GROUP_ORDER),
    )


def _build_attack_series(
    attack_type_names,
    attack_id_values,
    label_values,
    error_values,
    plot_error_values,
    threshold_value,
    *,
    dataset_name=None,
):
    grouped_scores = {}

    for attack_id, attack_name in enumerate(attack_type_names):
        attack_mask = (attack_id_values == attack_id) & (label_values != 0)
        if not attack_mask.any():
            continue

        group_name = _attack_group_name(attack_name, dataset_name=dataset_name)
        grouped = grouped_scores.setdefault(group_name, {"raw_scores": [], "scores": []})
        grouped["raw_scores"].append(error_values[attack_mask])
        grouped["scores"].append(plot_error_values[attack_mask])

    attack_series = {}
    for attack_name, grouped in grouped_scores.items():
        attack_raw_scores = np.concatenate(grouped["raw_scores"])
        attack_scores = np.concatenate(grouped["scores"])
        attack_series[attack_name] = {
            "raw_scores": attack_raw_scores,
            "scores": attack_scores,
            "detection_rate": float(np.mean(attack_raw_scores > threshold_value)),
        }

    return attack_series


def _attack_group_name(attack_name, *, dataset_name=None):
    normalized_dataset_name = str(dataset_name or "").strip().lower()
    normalized_attack_name = str(attack_name).strip().lower()
    if normalized_dataset_name.startswith("nf-cse-cic-ids2018-v3"):
        return _NF_CSE_CIC_IDS2018_V3_ATTACK_CATEGORY_NAMES.get(
            normalized_attack_name,
            str(attack_name),
        )

    return str(attack_name)


def _format_attack_display_name(attack_name):
    if attack_name in _ATTACK_DISPLAY_NAMES:
        return _ATTACK_DISPLAY_NAMES[attack_name]

    cleaned_name = str(attack_name).replace("_", " ").replace("-", " ")
    cleaned_name = re.sub(r"\s+", " ", cleaned_name).strip()
    return cleaned_name


def _format_autoencoder_display_name(ae_type):
    if ae_type is None:
        return "Attack Score Distribution"
    normalized = str(ae_type).strip().lower()
    return _AE_DISPLAY_NAMES.get(normalized, str(ae_type).replace("_", " ").title())


def _format_count(n):
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def _format_seed_filename_part(seed, run_name):
    if seed is not None:
        return f"seed_{seed}"
    if run_name:
        return f"run_{_slugify(run_name)}"
    return "seed_unknown"


def _point_sample(values, rng):
    n = len(values)
    if n <= 120:
        return values, 8.0, 0.35
    if n <= 5000:
        sample = rng.choice(values, size=min(n, 700), replace=False)
        return sample, 3.2, 0.18
    sample = rng.choice(values, size=min(n, 950), replace=False)
    return sample, 2.8, 0.12


def _visible_log_jitter(values, row_position, rng):
    log_values = np.log10(values)
    x_out = log_values.copy()
    y_out = np.full(len(values), row_position, dtype=float)
    if len(values) == 1:
        return np.power(10.0, x_out), y_out

    span = max(float(np.ptp(log_values)), 0.02)
    bin_width = max(span / 80.0, 0.012)
    if len(values) <= 120:
        x_jitter_max = 0.026
        y_jitter_max = 0.24
    else:
        x_jitter_max = min(bin_width * 0.45, 0.014)
        y_jitter_max = 0.19
    bins = np.round(log_values / bin_width).astype(int)

    for bin_id in np.unique(bins):
        indices = np.flatnonzero(bins == bin_id)
        count = len(indices)
        if count == 1:
            y_out[indices] += rng.normal(0.0, 0.018)
            continue

        if count <= 64:
            cols = int(np.ceil(np.sqrt(count)))
            rows = int(np.ceil(count / cols))
            order = rng.permutation(count)
            col = order % cols
            row = order // cols
            if cols > 1:
                x_offsets = (col - (cols - 1) / 2) / ((cols - 1) / 2) * x_jitter_max
            else:
                x_offsets = np.zeros(count)
            if rows > 1:
                y_offsets = (row - (rows - 1) / 2) / ((rows - 1) / 2) * y_jitter_max
            else:
                y_offsets = np.zeros(count)
            x_out[indices] += x_offsets
            y_out[indices] += y_offsets
        else:
            x_out[indices] += rng.uniform(-x_jitter_max, x_jitter_max, size=count)
            y_out[indices] += rng.uniform(-y_jitter_max, y_jitter_max, size=count)

    return np.power(10.0, x_out), y_out


def _slugify(value):
    text = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower())
    return text.strip("_") or "value"


def _save_figure(fig, output_path):
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight")


__all__ = [
    "plot_attack_score_distributions",
    "plot_precision_recall_auc_curve",
]
