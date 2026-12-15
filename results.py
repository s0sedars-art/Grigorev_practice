import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.animation import FFMpegWriter

import analysis as sy


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
AUDIO = RESULTS / "audio"
FIG = RESULTS / "latex" / "fig"
LATEX = ROOT.parent / "latex"

N_FFT = sy.N_FFT
HOP = sy.HOP

DEMO_ANALYSIS_PATH = RESULTS / "demo_analysis.json"
A4_ANALYSIS_PATH = RESULTS / "a4_analysis.json"

EST = {"chroma": "Chroma", "logchroma": "LogChroma", "peak": "Peak", "template": "Template"}
MAP = {"chromatic": "Chrom", "fifths": "Fifths", "physical": "Phys"}
SNR = {"inf": "Clean", "20": "High", "10": "Mid", "0": "Zero", "-5": "Low"}
TIMBRE = {"sine": "Sine", "saw": "Saw", "bright": "Bright"}
SIGMA = {4: "Low", 16: "Mid", 32: "High"}
WINDOW = {512: "Tiny", 1024: "Small", 2048: "Mid", 4096: "Big", 8192: "Huge"}
EXPONENT = {1: "One", 2: "Two", 4: "Four", 8: "Eight"}

MINUS = r"\ensuremath{-}"
ROW_END = r" \\ \hline"
WIDTH = 6.7

STYLES = {
    "chroma": ("o", "-", "#1f77b4"),
    "logchroma": ("s", "--", "#d62728"),
    "peak": ("^", ":", "#2ca02c"),
    "template": ("D", "-.", "#ff7f0e")
}

MAP_STYLES = {
    "chromatic": ("o", "-", "#1f77b4"),
    "fifths": ("s", "--", "#d62728"),
    "physical": ("^", ":", "#2ca02c")
}

MAP_SHORT = {"chromatic": "хром.", "fifths": "квинт.", "physical": "физ."}
CHORD_NAMES = {(0, "maj"): "C", (9, "min"): "Am", (5, "maj"): "F", (7, "maj"): "G"}
PITCH_TEX = [name.replace("#", r"\#") for name in sy.PITCH_NAMES]


def load_demo_analysis():
    if not DEMO_ANALYSIS_PATH.exists():
        raise FileNotFoundError("Не найден results/demo_analysis.json. Сначала выполните: python3 -c \"import analysis; analysis.analyze_demo_melodies()\"")
    data = json.loads(DEMO_ANALYSIS_PATH.read_text(encoding="utf-8"))
    for timbre in ("sine", "saw", "bright"):
        if timbre not in data["melodies"]:
            raise ValueError(f"В demo_analysis.json отсутствует тембр: {timbre}")
        for method in ("chroma", "logchroma", "peak", "template"):
            if method not in data["melodies"][timbre]["frames"]:
                raise ValueError(f"Нет результатов {method} для тембра {timbre}")
    return data


def load_a4_analysis():
    if not A4_ANALYSIS_PATH.exists():
        raise FileNotFoundError("Не найден results/a4_analysis.json. Сначала выполните: python3 -c \"import analysis; analysis.analyze_a4_demo()\"")
    data = json.loads(A4_ANALYSIS_PATH.read_text(encoding="utf-8"))
    for timbre in ("sine", "saw", "bright"):
        if timbre not in data["signals"]:
            raise ValueError(f"В a4_analysis.json отсутствует тембр: {timbre}")
        for method in ("chroma", "logchroma", "peak", "template"):
            if method not in data["signals"][timbre]["frames"]:
                raise ValueError(f"Нет результатов {method} для тембра {timbre}")
    return data


def demo_melody_data():
    analysis_data = load_demo_analysis()
    titles = {"sine": "Синусоидальный сигнал", "saw": "Пилообразный тембр", "bright": "Яркий тембр"}
    data = {}
    for timbre in ("sine", "saw", "bright"):
        source = analysis_data["melodies"][timbre]
        item = {"title": titles[timbre], "audio_file": source["audio_file"], "duration": source["duration"], "frames": {}, "colors": {}}
        for method in EST:
            frames = source["frames"][method]
            times = np.asarray([frame["time"] for frame in frames], dtype=float)
            estimates = np.asarray([frame["pitch_class"] for frame in frames], dtype=int)
            item["frames"][method] = {"times": times, "estimates": estimates}
            item["colors"][method] = {mapping: np.asarray([sy.palette(mapping)[pitch] for pitch in estimates]) for mapping in sy.MAPPINGS}
        data[timbre] = item
    return data


def interpolate_colors(colors, points_per_note=120):
    colors = np.asarray(colors, dtype=float)
    if len(colors) == 1:
        return np.repeat(colors, points_per_note, axis=0)
    linear = sy.srgb_to_linear(colors)
    result = []
    for i in range(len(linear) - 1):
        for j in range(points_per_note):
            alpha = j / points_per_note
            result.append(linear[i] * (1.0 - alpha) + linear[i + 1] * alpha)
    result.append(linear[-1])
    return sy.linear_to_srgb(np.asarray(result))


def make_demo_melody_figures():
    data = demo_melody_data()
    default_method = "chroma"
    fig, axes = plt.subplots(3, 3, figsize=(15, 8), sharex=True)
    for row, (timbre, item) in enumerate(data.items()):
        duration = item["duration"]
        for col, mapping in enumerate(sy.MAPPINGS):
            ax = axes[row, col]
            gradient = interpolate_colors(item["colors"][default_method][mapping])
            ax.imshow(gradient[None, :, :], aspect="auto", extent=[0, duration, 0, 1], interpolation="bilinear")
            ax.set(xlim=(0, duration), ylim=(0, 1), yticks=[])
            if row == 0:
                ax.set_title(sy.MAPPING_RU[mapping])
            if col == 0:
                ax.set_ylabel(item["title"])
            if row == 2:
                ax.set_xlabel("Время, с")
    fig.suptitle("Цветовое представление мелодии", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(RESULTS / "color_strip.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    old_images = ["melody.png", "color_transitions.png", "hsv_rgb.png", "hsv_rgb_demo.png"]
    for name in old_images:
        (RESULTS / name).unlink(missing_ok=True)
    print("Создан color_strip.png. Старые графики удалены.")


def make_png_figures(metrics):
    experiment = metrics["estimators"]
    labels = experiment["snr"]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, timbre in zip(axes, ("sine", "saw", "bright")):
        for method in sy.ESTIMATORS:
            values = [experiment["accuracy"][method][timbre][label] * 100 for label in labels]
            ax.plot(x, values, marker="o", linewidth=2, label=sy.ESTIMATOR_RU[method])
        ax.set_title(TIMBRE[timbre])
        ax.set_xticks(x, labels)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Отношение сигнал/шум, дБ")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Точность распознавания, %")
    axes[-1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Сравнение точности четырёх алгоритмов распознавания нот")
    fig.tight_layout()
    fig.savefig(RESULTS / "demo_estimator_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(15, 8))
    for ax, mapping in zip(axes, sy.MAPPINGS):
        palette = sy.palette(mapping)
        for pitch in range(12):
            ax.add_patch(Rectangle((pitch, 0), 1, 1, facecolor=palette[pitch], edgecolor="black", linewidth=0.5))
            ax.text(pitch + 0.5, 0.5, sy.PITCH_NAMES[pitch], ha="center", va="center", fontsize=8)
        ax.set(xlim=(0, 12), ylim=(0, 1), yticks=[], xticks=np.arange(12) + 0.5, xticklabels=sy.PITCH_NAMES)
        ax.set_ylabel(sy.MAPPING_RU[mapping])
    fig.suptitle("Преобразование двенадцати нот в цвета по трём правилам")
    fig.tight_layout()
    fig.savefig(RESULTS / "demo_color_palettes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, mapping in zip(axes, sy.MAPPINGS):
        lab = sy.srgb_to_lab(sy.palette(mapping))
        distances = sy.delta_e2000(lab[:, None, :], lab[None, :, :])
        image = ax.imshow(distances, origin="lower", aspect="equal")
        ax.set_title(sy.MAPPING_RU[mapping])
        ax.set_xticks(np.arange(12), sy.PITCH_NAMES, rotation=45, ha="right")
        ax.set_yticks(np.arange(12), sy.PITCH_NAMES)
        ax.set_xlabel("Нота")
        ax.set_ylabel("Нота")
        fig.colorbar(image, ax=ax, label="ΔE00")
    fig.suptitle("Различимость цветов: расстояние CIEDE2000")
    fig.tight_layout()
    fig.savefig(RESULTS / "demo_color_distances.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    noise = metrics["colour_noise"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for mapping in sy.MAPPINGS:
        ax.plot(noise["sigmas"], np.asarray(noise[mapping]) * 100, marker="o", linewidth=2, label=sy.MAPPING_RU[mapping])
    ax.set(xlabel="Среднеквадратичное отклонение шума RGB", ylabel="Точность восстановления ноты, %", ylim=(-3, 103), title="Устойчивость цветового кодирования к шуму")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "demo_color_noise.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def line_figure(name, x, series, labels, styles, xlabel, ylabel, ticks, ylim, height, bottom):
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    for key, values in series.items():
        marker, linestyle, colour = styles[key]
        ax.plot(x, values, marker=marker, linestyle=linestyle, color=colour, linewidth=2, markersize=8, label=labels[key])
    ax.set_xticks(x, ticks)
    ax.set(xlabel=xlabel, ylabel=ylabel, ylim=ylim)
    ax.grid(True, color="0.85")
    handles, texts = ax.get_legend_handles_labels()
    fig.legend(handles, texts, loc="lower center", ncol=1, frameon=False)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=bottom)
    save_fig(fig, name)


def make_figures(metrics):
    acc = metrics["estimators"]["mean_accuracy"]
    line_figure("fig_estimators", list(range(5)), {name: [acc[name][snr] for snr in ("inf", "20", "10", "0", "-5")] for name in sy.ESTIMATORS}, sy.ESTIMATOR_RU, STYLES, "Отношение сигнал/шум, дБ", "Доля верных оценок", ["без шума", "20", "10", "0", "-5"], (0, 1.05), 5.6, 0.42)

    noise = metrics["colour_noise"]
    line_figure("fig_colour_noise", list(range(len(noise["sigmas"]))), {key: noise[key] for key in sy.MAPPINGS}, sy.MAPPING_RU, MAP_STYLES, "Отклонение шума, уровней из 255", "Доля верных решений", [str(s) for s in noise["sigmas"]], (0.5, 1.05), 5.0, 0.36)

    win = metrics["windows"]
    fig, ax = plt.subplots(figsize=(WIDTH, 5.2))
    for key, size in (("peak", 9), ("chroma", 7), ("template", 5)):
        marker, style, colour = STYLES[key]
        ax.plot(win["window_ms"], win["accuracy"][key], marker=marker, linestyle=style, color=colour, linewidth=2, markersize=size, label=sy.ESTIMATOR_RU[key])
    ax.set_xscale("log", base=2)
    ax.set_xticks(win["window_ms"], [f"{v:.0f}" for v in win["window_ms"]])
    ax.set(xlabel="Длина окна, мс", ylabel="Доля верных кадров", ylim=(0, 1.05))
    ax.minorticks_off()
    ax.grid(True, color="0.85")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.34)
    save_fig(fig, "fig_windows")

    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.6))
    for ax, mapping in zip(axes, sy.MAPPINGS):
        ax.imshow(sy.palette(mapping)[None, :, :], aspect="auto")
        ax.set(yticks=[], xticks=range(12), xticklabels=PITCH_TEX, title=sy.MAPPING_RU[mapping].capitalize())
    fig.subplots_adjust(left=0.03, right=0.97, top=0.94, bottom=0.06, hspace=0.95)
    save_fig(fig, "fig_palettes")

    audio = sy.progression_audio()
    mag = sy.stft_magnitude(audio, sy.N_FFT, sy.HOP)
    chroma = sy.chroma_matrix(mag, sy.N_FFT)
    total = len(audio) / sy.SR
    relative = chroma / np.maximum(chroma.max(axis=0, keepdims=True), 1e-12)

    fig = plt.figure(figsize=(WIDTH, 6.2))
    grid = fig.add_gridspec(4, 1, height_ratios=[6, 0.8, 0.8, 0.8], hspace=0.35)
    top = fig.add_subplot(grid[0])
    top.imshow(sy.palette("fifths")[:, None, :] * relative[:, :, None], aspect="auto", origin="lower", extent=[0, total, -0.5, 11.5], interpolation="nearest")
    top.set(yticks=range(12), yticklabels=PITCH_TEX, xticks=[])
    for i, chord in enumerate(sy.PROGRESSION):
        top.axvline(i * sy.CHORD_S, color="white", linewidth=1)
        top.text((i + 0.5) * sy.CHORD_S, 11, CHORD_NAMES[chord], color="white", ha="center", va="center")
    for row, mapping in enumerate(sy.MAPPINGS, start=1):
        ax = fig.add_subplot(grid[row])
        ax.imshow(sy.mix_colour(relative ** 2, sy.palette(mapping))[None, :, :], aspect="auto", extent=[0, total, 0, 1], interpolation="nearest")
        ax.set(yticks=[0.5], yticklabels=[MAP_SHORT[mapping]])
        if row < 3:
            ax.set_xticks([])
        else:
            ax.set_xlabel("Время, с")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.98, bottom=0.1)
    save_fig(fig, "fig_progression")
    print(f"PDF-графики сохранены: {FIG}")


def pct(value, digits=1):
    return f"{value * 100:.{digits}f}"


def define(name, value):
    return r"\newcommand{\%s}{%s\xspace}" % (name, value)


def signed(value, digits=2):
    return (MINUS if value < 0 else "") + f"{abs(value):.{digits}f}"


def spaced(number):
    return f"{number:,}".replace(",", "~") if number >= 10000 else str(number)


def bib_entries():
    bib = LATEX / "Bib.bib"
    if not bib.exists():
        return []
    entries = []
    content = bib.read_text(encoding="utf-8")
    pattern = r"@(\w+)\{([^,]+),(.*?)\n\}"
    for kind, key, body in re.findall(pattern, content, flags=re.S):
        year_match = re.search(r"year\s*=\s*\{(\d{4})\}", body)
        if year_match:
            entries.append({"kind": kind, "year": int(year_match.group(1)), "foreign": bool(re.search(r"language\s*=\s*\{english\}", body))})
    return entries


def report_macros(m):
    lines = [
        r"\xspaceaddexceptions{\%}",
        define("NumSampleRate", spaced(sy.SR)),
        define("NumNfft", spaced(N_FFT)),
        define("NumHop", spaced(HOP)),
        define("NumSeed", str(sy.SEED)),
        define("NumWindowMs", f"{N_FFT / sy.SR * 1000:.1f}")
    ]
    est = m["estimators"]
    lines += [
        define("NumNotesPerTimbre", str(est["notes_per_timbre"])),
        define("NumSignals", str(est["notes_per_timbre"] * len(TIMBRE))),
        define("NumTrials", str(est["notes_per_timbre"] * len(TIMBRE) * len(SNR)))
    ]
    rows = []
    for name, tag in EST.items():
        for snr, word in SNR.items():
            lines.append(define(f"NumAcc{tag}{word}", pct(est["mean_accuracy"][name][snr])))
        for timbre, word in TIMBRE.items():
            lines.append(define(f"NumAcc{tag}{word}Clean", pct(est["accuracy"][name][timbre]["inf"])))
        offsets = est["error_offsets"][name]
        lines.extend([define(f"Num{tag}Errors", str(sum(offsets))), define(f"Num{tag}FifthShare", pct(offsets[7] / max(sum(offsets), 1), 0))])
        rows.append(f"{sy.ESTIMATOR_RU[name].capitalize()} & " + " & ".join(pct(est["accuracy"][name][t]["inf"]) for t in TIMBRE) + ROW_END)
    lines.append(r"\newcommand{\tableEstimatorRows}{%" + "\n" + "\n".join(rows) + "}")

    pal = m["palettes"]
    rows = []
    for mapping, tag in MAP.items():
        p = pal[mapping]
        for key, suffix in (("min_pair", "MinPair"), ("mean_pair", "MeanPair"), ("min_semitone", "MinSemi"), ("mean_semitone", "MeanSemi"), ("mean_fifth", "MeanFifth")):
            lines.append(define(f"Num{suffix}{tag}", f"{p[key]:.1f}"))
        lines.extend([define(f"NumPitchClose{tag}", str(p["close_pairs"])), define(f"NumPitchIdent{tag}", str(p["identical_pairs"])), define(f"NumRho{tag}", signed(p["rho"])), define(f"NumPval{tag}", f"{p['p_value']:.3f}")])
        rows.append(" & ".join([sy.MAPPING_RU[mapping].capitalize(), f"{p['min_pair']:.1f}", f"{p['mean_pair']:.1f}", f"{p['mean_semitone']:.1f}", f"{p['mean_fifth']:.1f}", signed(p["rho"])]) + ROW_END)
    lines.append(r"\newcommand{\tablePaletteRows}{%" + "\n" + "\n".join(rows) + "}")

    noise = m["colour_noise"]
    for mapping, tag in MAP.items():
        for sigma, word in SIGMA.items():
            lines.append(define(f"NumColNoise{tag}{word}", pct(noise[mapping][sy.COLOUR_SIGMAS.index(sigma)])))
    lines.extend([define("NumColTrials", spaced(noise["trials"] * 12)), define("NumPitchPairs", "66")])
    for pitch, word in ((0, "C"), (11, "B")):
        lines.append(define(f"NumLambda{word}", f"{sy.SPEED_OF_LIGHT / (sy.LIGHT_C_HZ * 2 ** (pitch / 12)) * 1e9:.1f}"))
    lines.append(define("NumLightBase", f"{sy.LIGHT_C_HZ / 1e12:.0f}"))

    win = m["windows"]
    rows = []
    for i, size in enumerate(sy.WINDOWS):
        word = WINDOW[size]
        lines.append(define(f"NumWinMs{word}", f"{win['window_ms'][i]:.1f}"))
        for name, tag in EST.items():
            lines.append(define(f"NumWinAcc{tag}{word}", pct(win["accuracy"][name][i])))
        latency = win["latency_ms"]["template"][i]
        lines.extend([define(f"NumWinLat{word}", "-" if latency is None else f"{latency:.1f}"), define(f"NumWinRecovered{word}", pct(win["recovered"]["template"][i], 0))])
        rows.append(" & ".join([f"{win['window_ms'][i]:.1f}", pct(win["accuracy"]["chroma"][i]), pct(win["accuracy"]["peak"][i]), pct(win["accuracy"]["template"][i]), "-" if latency is None else f"{latency:.1f}", pct(win["recovered"]["template"][i], 0)]) + ROW_END)
    lines.append(r"\newcommand{\tableWindowRows}{%" + "\n" + "\n".join(rows) + "}")

    for word, start, stop in (("All", 1, len(sy.WINDOWS)), ("Mid", 1, 3)):
        floor = min(win["accuracy"][name][i] for name in ("chroma", "peak", "template") for i in range(start, stop))
        lines.append(define(f"NumWinAccFloor{word}", pct(floor)))
    lines.extend([define("NumFreqStep", f"{sy.SR / N_FFT:.2f}"), define("NumFreqStepTiny", f"{sy.SR / sy.WINDOWS[0]:.1f}"), define("NumSemitoneCFour", f"{float(sy.midi_to_freq(61) - sy.midi_to_freq(60)):.1f}")])

    chords = m["chords"]
    lines.extend([define("NumChordFrames", str(chords["frames"])), define("NumChordPairs", str(chords["total_pairs"])), define("NumChordThreshold", f"{chords['distinct_threshold']:.0f}")])
    rows = []
    for mapping, tag in MAP.items():
        data = chords[mapping]
        lines.extend([define(f"NumClosePairs{tag}", str(data["close_pairs"])), define(f"NumChordMin{tag}", f"{data['min_pair']:.1f}"), define(f"NumChordMean{tag}", f"{data['mean_pair']:.1f}")])
        for exponent, word in EXPONENT.items():
            d = data["by_exponent"][str(exponent)]
            lines.extend([define(f"NumChordAcc{tag}{word}", pct(d["accuracy"])), define(f"NumChordDelta{tag}{word}", f"{d['mean_delta']:.1f}")])
    for exponent in sy.SHARPEN:
        cells = [pct(chords[mp]["by_exponent"][str(exponent)]["accuracy"]) for mp in MAP]
        cells += [f"{chords[mp]['by_exponent'][str(exponent)]['mean_delta']:.1f}" for mp in MAP]
        rows.append(" & ".join([str(exponent)] + cells) + ROW_END)
    lines.append(r"\newcommand{\tableChordRows}{%" + "\n" + "\n".join(rows) + "}")

    entries = bib_entries()
    total = len(entries)
    foreign = sum(entry["foreign"] for entry in entries)
    if total:
        bib_rows = [
            ("Общее число источников", total, "не менее 10"),
            ("Русскоязычные источники", total - foreign, "не менее 7"),
            ("Иностранные источники", foreign, "не менее 2, не более 50\\%"),
            ("Источники за последние 10 лет", sum(e["year"] >= 2016 for e in entries), "не менее 7")
        ]
        lines += [
            define("NumBibAll", str(total)),
            define("NumBibRussian", str(total - foreign)),
            define("NumBibForeign", str(foreign)),
            define("NumBibForeignShare", pct(foreign / total, 0)),
            define("NumBibRecent", str(sum(e["year"] >= 2016 for e in entries))),
            define("NumBibPeriodical", str(sum(e["kind"] == "article" and e["year"] >= 2010 for e in entries))),
            define("NumBibCentury", str(sum(e["year"] >= 2001 for e in entries))),
            r"\newcommand{\tableBibRows}{%" + "\n" + "\n".join(f"{name} & {value} & {requirement}{ROW_END}" for name, value, requirement in bib_rows) + "}"
        ]
    return "\n".join(lines) + "\n"


def make_report(metrics):
    LATEX.mkdir(parents=True, exist_ok=True)
    output = LATEX / "Generated.tex"
    output.write_text(report_macros(metrics), encoding="utf-8")
    print(f"LaTeX сохранён: {output}")


def make_a4_videos():
    analysis_data = load_a4_analysis()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Для создания MP4 нужен ffmpeg. Установите: brew install ffmpeg")
    video_root = RESULTS / "videos" / "a4"
    video_root.mkdir(parents=True, exist_ok=True)
    palette = sy.palette("chromatic")
    fps = 30
    algorithm_names = {"chroma": "Chroma", "logchroma": "LogChroma", "peak": "Spectral Peak", "template": "Harmonic Template"}

    for timbre in ("sine", "saw", "bright"):
        signal_data = analysis_data["signals"][timbre]
        wav_path = AUDIO / signal_data["audio_file"]
        if not wav_path.exists():
            raise FileNotFoundError(f"Не найден WAV-файл: {wav_path}")
        duration = float(signal_data["duration"])
        if duration <= 0:
            raise ValueError(f"Некорректная длительность WAV: {wav_path}")
        folder = video_root / timbre
        folder.mkdir(parents=True, exist_ok=True)
        frame_count = max(2, int(np.ceil(duration * fps)))
        video_times = np.arange(frame_count) / fps
        video_times = np.minimum(video_times, max(0.0, duration - 1.0 / fps))

        for method, title in algorithm_names.items():
            frames = signal_data["frames"][method]
            analysis_times = np.asarray([frame["time"] for frame in frames], dtype=float)
            estimates = np.asarray([frame["pitch_class"] for frame in frames], dtype=int)
            if len(analysis_times) == 0:
                raise ValueError(f"Нет кадров анализа: {timbre}, {method}")
            silent_path = folder / f"{method}_silent.mp4"
            final_path = folder / f"{method}.mp4"
            fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#10131c")
            ax = fig.add_axes([0, 0, 1, 1], facecolor="#10131c")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.text(0.07, 0.88, "SOUND → COLOR", color="white", fontsize=18, weight="bold", transform=ax.transAxes)
            ax.text(0.07, 0.79, f"A4 / {timbre.upper()} / {title}", color="#b9c3d6", fontsize=15, transform=ax.transAxes)
            color_patch = Rectangle((0.07, 0.43), 0.86, 0.25, facecolor=palette[0], edgecolor="white", linewidth=1.2)
            ax.add_patch(color_patch)
            note_text = ax.text(0.07, 0.32, "Нота: —", color="white", fontsize=23, weight="bold", transform=ax.transAxes)
            rgb_text = ax.text(0.07, 0.23, "RGB: —", color="#d5dbea", fontsize=14, transform=ax.transAxes)
            hex_text = ax.text(0.07, 0.17, "HEX: —", color="#d5dbea", fontsize=14, transform=ax.transAxes)
            time_text = ax.text(0.93, 0.08, "0.00 с", color="#b9c3d6", fontsize=12, ha="right", transform=ax.transAxes)
            progress_bg = Rectangle((0.07, 0.08), 0.82, 0.012, facecolor="#343b4b", edgecolor="none")
            progress = Rectangle((0.07, 0.08), 0.0, 0.012, facecolor="#ffffff", edgecolor="none")
            ax.add_patch(progress_bg)
            ax.add_patch(progress)
            writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=2200, extra_args=["-pix_fmt", "yuv420p"])

            with writer.saving(fig, str(silent_path), dpi=100):
                for t in video_times:
                    idx = int(np.argmin(np.abs(analysis_times - t)))
                    pitch = int(estimates[idx])
                    color = palette[pitch]
                    rgb = np.clip(np.rint(color * 255), 0, 255).astype(int)
                    color_patch.set_facecolor(color)
                    note_text.set_text(f"Нота: {sy.PITCH_NAMES_RU[pitch].upper()} ({sy.PITCH_NAMES[pitch]})")
                    rgb_text.set_text(f"RGB: ({rgb[0]}, {rgb[1]}, {rgb[2]})")
                    hex_text.set_text(f"HEX: #{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}")
                    time_text.set_text(f"{t:0.2f} с")
                    progress.set_width(0.82 * min(1.0, t / duration))
                    writer.grab_frame()
            plt.close(fig)

            subprocess.run([ffmpeg, "-y", "-i", str(silent_path), "-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(final_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            silent_path.unlink(missing_ok=True)
            print(f"Видео A4: {final_path}")
    print(f"12 видео A4 сохранены: {video_root}")


def make_audio_videos():
    analysis_data = load_demo_analysis()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Для создания MP4 нужен ffmpeg. Установите: brew install ffmpeg")
    video_root = RESULTS / "videos"
    video_root.mkdir(parents=True, exist_ok=True)
    palette = sy.palette("chromatic")
    fps = 30
    algorithm_names = {"chroma": "Chroma", "logchroma": "LogChroma", "peak": "Spectral Peak", "template": "Harmonic Template"}

    for timbre in ("sine", "saw", "bright"):
        melody_data = analysis_data["melodies"][timbre]
        wav_path = AUDIO / melody_data["audio_file"]
        if not wav_path.exists():
            raise FileNotFoundError(f"Не найден WAV-файл: {wav_path}. Сначала запустите sound.py.")
        duration = float(melody_data["duration"])
        if duration <= 0:
            raise ValueError(f"Некорректная длительность WAV: {wav_path}")
        folder = video_root / timbre
        folder.mkdir(parents=True, exist_ok=True)
        frame_count = max(2, int(np.ceil(duration * fps)))
        video_times = np.arange(frame_count) / fps
        video_times = np.minimum(video_times, max(0.0, duration - 1.0 / fps))

        for method, title in algorithm_names.items():
            frames = melody_data["frames"][method]
            analysis_times = np.asarray([frame["time"] for frame in frames], dtype=float)
            estimates = np.asarray([frame["pitch_class"] for frame in frames], dtype=int)
            if len(analysis_times) == 0:
                raise ValueError(f"Нет кадров анализа: {timbre}, {method}")
            silent_path = folder / f"{method}_silent.mp4"
            final_path = folder / f"{method}.mp4"
            fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#10131c")
            ax = fig.add_axes([0, 0, 1, 1], facecolor="#10131c")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.text(0.07, 0.88, "SOUND → COLOR", color="white", fontsize=18, weight="bold", transform=ax.transAxes)
            ax.text(0.07, 0.79, f"{timbre.upper()} / {title}", color="#b9c3d6", fontsize=15, transform=ax.transAxes)
            color_patch = Rectangle((0.07, 0.43), 0.86, 0.25, facecolor=palette[0], edgecolor="white", linewidth=1.2)
            ax.add_patch(color_patch)
            note_text = ax.text(0.07, 0.32, "Нота: —", color="white", fontsize=23, weight="bold", transform=ax.transAxes)
            rgb_text = ax.text(0.07, 0.23, "RGB: —", color="#d5dbea", fontsize=14, transform=ax.transAxes)
            hex_text = ax.text(0.07, 0.17, "HEX: —", color="#d5dbea", fontsize=14, transform=ax.transAxes)
            time_text = ax.text(0.93, 0.08, "0.00 с", color="#b9c3d6", fontsize=12, ha="right", transform=ax.transAxes)
            progress_bg = Rectangle((0.07, 0.08), 0.82, 0.012, facecolor="#343b4b", edgecolor="none")
            progress = Rectangle((0.07, 0.08), 0.0, 0.012, facecolor="#ffffff", edgecolor="none")
            ax.add_patch(progress_bg)
            ax.add_patch(progress)
            writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=2200, extra_args=["-pix_fmt", "yuv420p"])

            with writer.saving(fig, str(silent_path), dpi=100):
                for t in video_times:
                    idx = int(np.argmin(np.abs(analysis_times - t)))
                    pitch = int(estimates[idx])
                    color = palette[pitch]
                    rgb = np.clip(np.rint(color * 255), 0, 255).astype(int)
                    color_patch.set_facecolor(color)
                    note_text.set_text(f"Нота: {sy.PITCH_NAMES_RU[pitch].upper()} ({sy.PITCH_NAMES[pitch]})")
                    rgb_text.set_text(f"RGB: ({rgb[0]}, {rgb[1]}, {rgb[2]})")
                    hex_text.set_text(f"HEX: #{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}")
                    time_text.set_text(f"{t:0.2f} с")
                    progress.set_width(0.82 * min(1.0, t / duration))
                    writer.grab_frame()
            plt.close(fig)

            subprocess.run([ffmpeg, "-y", "-i", str(silent_path), "-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(final_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            silent_path.unlink(missing_ok=True)
            print(f"Видео: {final_path}")
    print(f"12 видео с мелодиями сохранены: {video_root}")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Сначала запустите analysis.run_all(): {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    print("Создание цветовой дорожки")
    make_demo_melody_figures()
    print("Создание PNG-графиков")
    make_png_figures(metrics)
    print("Создание PDF-графиков")
    make_figures(metrics)
    print("Создание данных LaTeX")
    make_report(metrics)
    print("Создание видео A4")
    make_a4_videos()
    print("Создание видео с мелодиями")
    make_audio_videos()
    print("Готово: графики, LaTeX и 24 видео созданы.")


if __name__ == "__main__":
    main()