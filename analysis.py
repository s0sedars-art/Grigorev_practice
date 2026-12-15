
import json
import wave
from pathlib import Path
from math import gcd

import numpy as np
from scipy.stats import spearmanr
import sound as sg

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
SR = sg.SR
A4_HZ = 440.0
FMIN, FMAX = 55.0, 4000.0
HARMONICS = 8
PITCH_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
PITCH_NAMES_RU = ('до', 'до-диез', 'ре', 'ре-диез', 'ми', 'фа', 'фа-диез', 'соль', 'соль-диез', 'ля', 'ля-диез', 'си')
MAPPINGS = ('chromatic', 'fifths', 'physical')
MAPPING_RU = {'chromatic': 'хроматический круг', 'fifths': 'квинтовый круг', 'physical': 'физическое масштабирование'}
JUST_RATIOS = {1: (16, 15), 2: (9, 8), 3: (6, 5), 4: (5, 4), 5: (4, 3), 6: (45, 32), 7: (3, 2), 8: (8, 5), 9: (5, 3), 10: (9, 5), 11: (15, 8)}
LIGHT_C_HZ = 400e12
SPEED_OF_LIGHT = 299792458.0
RED_LIMIT_NM = 650.0
RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.072175], [0.0193339, 0.1191920, 0.9503041]])
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
WHITE_XYZ = RGB_TO_XYZ @ np.ones(3)


def midi_to_freq(midi):
    return A4_HZ * 2.0 ** ((np.asarray(midi, dtype=float) - 69.0) / 12.0)


def freq_to_midi(freq):
    return 69.0 + 12.0 * np.log2(np.asarray(freq, dtype=float) / A4_HZ)


def stft_magnitude(x, n_fft, hop):
    x = np.asarray(x, dtype=float)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = 1 + (len(x) - n_fft) // hop
    index = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
    return np.abs(np.fft.rfft(x[index] * window, axis=1)).T


def bin_classes(n_fft, sr=SR):
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    valid = (freqs >= FMIN) & (freqs <= FMAX)
    pitch_class = np.mod(np.rint(freq_to_midi(freqs[valid])).astype(int), 12)
    return valid, pitch_class


def chroma_matrix(mag, n_fft, sr=SR, compress=False, gamma=100.0):
    mag = np.asarray(mag, dtype=float)
    if mag.ndim == 1:
        mag = mag[:, None]
    valid, pitch_class = bin_classes(n_fft, sr)
    part = mag[valid]
    if compress:
        part = np.log1p(gamma * part / (part.max(axis=0, keepdims=True) + 1e-12))
    out = np.zeros((12, part.shape[1]))
    np.add.at(out, pitch_class, part)
    return out


def estimate_chroma_argmax(mag, n_fft, sr=SR):
    return int(np.argmax(chroma_matrix(mag, n_fft, sr)[:, 0]))


def estimate_log_chroma_argmax(mag, n_fft, sr=SR):
    return int(np.argmax(chroma_matrix(mag, n_fft, sr, compress=True)[:, 0]))


def estimate_spectral_peak(mag, n_fft, sr=SR):
    mag = np.asarray(mag, dtype=float)
    valid, _ = bin_classes(n_fft, sr)
    candidates = np.flatnonzero(valid)
    k = candidates[np.argmax(mag[candidates])]
    delta = 0.0
    if 0 < k < len(mag) - 1:
        a, b, c = np.log(mag[k - 1:k + 2] + 1e-12)
        denominator = a - 2.0 * b + c
        if denominator != 0.0:
            delta = 0.5 * (a - c) / denominator
    freq = (k + delta) * sr / n_fft
    return int(np.mod(np.rint(freq_to_midi(freq)), 12).item())


def estimate_harmonic_template(mag, n_fft, sr=SR):
    chroma = chroma_matrix(mag, n_fft, sr)[:, 0]
    offsets = np.rint(12.0 * np.log2(np.arange(1, HARMONICS + 1))).astype(int)
    score = np.zeros(12)
    for root in range(12):
        score[root] = sum(chroma[(root + offset) % 12] / (k + 1) for k, offset in enumerate(offsets))
    return int(np.argmax(score))


ESTIMATORS = {
    'chroma': estimate_chroma_argmax,
    'logchroma': estimate_log_chroma_argmax,
    'peak': estimate_spectral_peak,
    'template': estimate_harmonic_template
}
ESTIMATOR_RU = {
    'chroma': 'максимум хромаграммы',
    'logchroma': 'хромаграмма с логарифмическим сжатием',
    'peak': 'максимум спектра',
    'template': 'гармонический шаблон'
}


def hsv_to_rgb(h, s, v):
    h = np.asarray(h, dtype=float)
    s = np.broadcast_to(np.asarray(s, dtype=float), h.shape)
    v = np.broadcast_to(np.asarray(v, dtype=float), h.shape)
    sector = h % 360.0 / 60.0
    i = np.floor(sector).astype(int) % 6
    f = sector - np.floor(sector)
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def srgb_to_linear(c):
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


def srgb_to_lab(rgb):
    xyz = srgb_to_linear(rgb) @ RGB_TO_XYZ.T / WHITE_XYZ
    f = np.where(xyz > (6.0 / 29.0) ** 3, np.cbrt(xyz), xyz / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e2000(lab1, lab2):
    lab1, lab2 = np.broadcast_arrays(np.asarray(lab1, dtype=float), np.asarray(lab2, dtype=float))
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    c_mean = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2.0
    g = 0.5 * (1.0 - np.sqrt(c_mean ** 7 / (c_mean ** 7 + 25.0 ** 7)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    product = c1p * c2p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where(product == 0.0, 0.0, dh)
    d_big_h = 2.0 * np.sqrt(product) * np.sin(np.radians(dh) / 2.0)
    l_mean = (l1 + l2) / 2.0
    c_mean_p = (c1p + c2p) / 2.0
    h_sum = h1p + h2p
    h_mean = np.where(np.abs(h1p - h2p) <= 180.0, h_sum / 2.0, np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0))
    h_mean = np.where(product == 0.0, h_sum, h_mean)
    t = 1.0 - 0.17 * np.cos(np.radians(h_mean - 30.0)) + 0.24 * np.cos(np.radians(2.0 * h_mean)) + 0.32 * np.cos(np.radians(3.0 * h_mean + 6.0)) - 0.20 * np.cos(np.radians(4.0 * h_mean - 63.0))
    d_theta = 30.0 * np.exp(-(((h_mean - 275.0) / 25.0) ** 2))
    r_c = 2.0 * np.sqrt(c_mean_p ** 7 / (c_mean_p ** 7 + 25.0 ** 7))
    s_l = 1.0 + 0.015 * (l_mean - 50.0) ** 2 / np.sqrt(20.0 + (l_mean - 50.0) ** 2)
    s_c = 1.0 + 0.045 * c_mean_p
    s_h = 1.0 + 0.015 * c_mean_p * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c
    dl = (l2 - l1) / s_l
    dc = (c2p - c1p) / s_c
    dhh = d_big_h / s_h
    return np.sqrt(dl ** 2 + dc ** 2 + dhh ** 2 + r_t * dc * dhh)


def _lobe(lam, mu, s1, s2):
    return np.exp(-0.5 * ((lam - mu) / np.where(lam < mu, s1, s2)) ** 2)


def wavelength_to_srgb(lam_nm):
    lam = np.clip(np.asarray(lam_nm, dtype=float), 380.0, RED_LIMIT_NM)
    x = 1.056 * _lobe(lam, 599.8, 37.9, 31.0) + 0.362 * _lobe(lam, 442.0, 16.0, 26.7) - 0.065 * _lobe(lam, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(lam, 568.8, 46.9, 40.5) + 0.286 * _lobe(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(lam, 437.0, 11.8, 36.0) + 0.681 * _lobe(lam, 459.0, 26.0, 13.8)
    linear = np.clip(np.stack([x, y, z], axis=-1) @ XYZ_TO_RGB.T, 0.0, None)
    return linear_to_srgb(linear / linear.max(axis=-1, keepdims=True))


def palette(mapping):
    pc = np.arange(12)
    if mapping == 'chromatic':
        return hsv_to_rgb(30.0 * pc, 1.0, 1.0)
    if mapping == 'fifths':
        return hsv_to_rgb(30.0 * (7 * pc % 12), 1.0, 1.0)
    if mapping == 'physical':
        wavelength = SPEED_OF_LIGHT / (LIGHT_C_HZ * 2.0 ** (pc / 12.0)) * 1e9
        return wavelength_to_srgb(wavelength)
    raise ValueError(f'Неизвестное правило: {mapping}')


def mix_colour(weights, pal):
    weights = np.asarray(weights, dtype=float)
    if weights.ndim == 1:
        weights = weights[:, None]
    share = weights / np.maximum(weights.sum(axis=0, keepdims=True), 1e-12)
    return linear_to_srgb(share.T @ srgb_to_linear(pal))


def euler_gradus(p, q):
    n = p * q // gcd(p, q)
    value = 1
    divisor = 2
    while n > 1:
        while n % divisor == 0:
            value += divisor - 1
            n //= divisor
        divisor += 1
    return value


SEED = 42
N_FFT = 4096
HOP = 1024
SNRS = [None, 20.0, 10.0, 0.0, -5.0]
SNR_LABELS = ['inf', '20', '10', '0', '-5']
WINDOWS = [512, 1024, 2048, 4096, 8192]
NOTE_S = 0.25
MELODY_LEN = 16
COLOUR_SIGMAS = [4, 8, 16, 24, 32]
COLOUR_TRIALS = 400
DISTINCT_DE = 5.0
PROGRESSION = [(0, 'maj'), (9, 'min'), (5, 'maj'), (7, 'maj')]
CHORD_S = 1.0
TRIADS = {'maj': (0, 4, 7), 'min': (0, 3, 7)}
SHARPEN = [1, 2, 4, 8]


def run_estimator_experiment():
    bank = sg.signal_bank()
    names = list(ESTIMATORS)
    correct = {n: {t: {s: 0 for s in SNR_LABELS} for t in sg.TIMBRES} for n in names}
    errors = {n: [0] * 12 for n in names}
    per_timbre = {t: sum(1 for b in bank if b['timbre'] == t) for t in sg.TIMBRES}
    for si, snr in enumerate(SNRS):
        for i, item in enumerate(bank):
            rng = np.random.default_rng(SEED + 1000 * si + i)
            x = sg.add_noise(sg.render_note(item['midi'], item['timbre']), snr, rng)
            spectrum = stft_magnitude(x, N_FFT, HOP).mean(axis=1)
            truth = item['midi'] % 12
            for n in names:
                estimate = ESTIMATORS[n](spectrum, N_FFT)
                if estimate == truth:
                    correct[n][item['timbre']][SNR_LABELS[si]] += 1
                else:
                    errors[n][(estimate - truth) % 12] += 1
    accuracy = {n: {t: {s: correct[n][t][s] / per_timbre[t] for s in SNR_LABELS} for t in sg.TIMBRES} for n in names}
    mean_accuracy = {n: {s: float(np.mean([accuracy[n][t][s] for t in sg.TIMBRES])) for s in SNR_LABELS} for n in names}
    return {'notes_per_timbre': per_timbre['sine'], 'snr': SNR_LABELS, 'accuracy': accuracy, 'mean_accuracy': mean_accuracy, 'error_offsets': errors}


def run_palette_experiment():
    gradus = {i: euler_gradus(*JUST_RATIOS[i]) for i in range(1, 12)}
    result = {'gradus': gradus}
    for mapping in MAPPINGS:
        lab = srgb_to_lab(palette(mapping))
        de = delta_e2000(lab[:, None, :], lab[None, :, :])
        upper = de[np.triu_indices(12, k=1)]
        interval_mean = {i: float(np.mean([de[p, (p + i) % 12] for p in range(12)])) for i in range(1, 12)}
        rho, p_value = spearmanr([gradus[i] for i in range(1, 12)], [interval_mean[i] for i in range(1, 12)])
        result[mapping] = {'min_pair': float(upper.min()), 'mean_pair': float(upper.mean()), 'close_pairs': int((upper < DISTINCT_DE).sum()), 'identical_pairs': int((upper < 0.01).sum()), 'min_semitone': float(min(de[p, (p + 1) % 12] for p in range(12))), 'mean_semitone': float(np.mean([de[p, (p + 1) % 12] for p in range(12)])), 'mean_fifth': float(interval_mean[7]), 'interval_mean': interval_mean, 'rho': float(rho), 'p_value': float(p_value)}
    return result


def run_colour_noise_experiment():
    result = {'sigmas': COLOUR_SIGMAS, 'trials': COLOUR_TRIALS}
    for mi, mapping in enumerate(MAPPINGS):
        base = np.rint(palette(mapping) * 255.0)
        reference = srgb_to_lab(base / 255.0)
        truth = np.repeat(np.arange(12), COLOUR_TRIALS)
        accuracy = []
        for si, sigma in enumerate(COLOUR_SIGMAS):
            rng = np.random.default_rng(SEED + 100 * mi + si)
            noisy = np.rint(np.clip(base[truth] + rng.normal(0.0, sigma, (len(truth), 3)), 0.0, 255.0))
            lab = srgb_to_lab(noisy / 255.0)
            predicted = np.argmin(delta_e2000(lab[:, None, :], reference[None, :, :]), axis=1)
            accuracy.append(float(np.mean(predicted == truth)))
        result[mapping] = accuracy
    return result


def melody_audio():
    rng = np.random.default_rng(SEED)
    midis = []
    while len(midis) < MELODY_LEN:
        candidate = 60 + int(rng.integers(0, 12))
        if not midis or candidate != midis[-1]:
            midis.append(candidate)
    audio = np.concatenate([sg.render_note(midi, 'saw', NOTE_S) for midi in midis])
    return midis, audio


def run_window_experiment():
    midis, audio = melody_audio()
    truth_pc = np.array(midis) % 12
    result = {'windows': WINDOWS, 'window_ms': [w / SR * 1000.0 for w in WINDOWS], 'accuracy': {}, 'latency_ms': {}, 'recovered': {}}
    for name in ESTIMATORS:
        result['accuracy'][name] = []
        result['latency_ms'][name] = []
        result['recovered'][name] = []
    for n_fft in WINDOWS:
        hop = max(n_fft // 4, 128)
        mag = stft_magnitude(audio, n_fft, hop)
        centres = (np.arange(mag.shape[1]) * hop + n_fft / 2.0) / SR
        note_index = np.minimum((centres // NOTE_S).astype(int), MELODY_LEN - 1)
        for name, estimator in ESTIMATORS.items():
            estimate = np.array([estimator(mag[:, j], n_fft) for j in range(mag.shape[1])])
            result['accuracy'][name].append(float(np.mean(estimate == truth_pc[note_index])))
            delays = []
            for k in range(MELODY_LEN):
                inside = np.flatnonzero((centres >= k * NOTE_S) & (centres < (k + 1) * NOTE_S) & (estimate == truth_pc[k]))
                if len(inside):
                    delays.append((centres[inside[0]] - k * NOTE_S) * 1000.0)
            result['latency_ms'][name].append(float(np.mean(delays)) if delays else None)
            result['recovered'][name].append(len(delays) / MELODY_LEN)
    return result


def chord_colours(pal):
    colours = []
    labels = []
    for root in range(12):
        for kind, steps in TRIADS.items():
            weights = np.zeros(12)
            weights[[(root + s) % 12 for s in steps]] = 1.0
            colours.append(mix_colour(weights, pal)[0])
            labels.append((root, kind))
    return np.array(colours), labels


def progression_audio():
    parts = [sg.render_chord([60 + root + s for s in TRIADS[kind]], 'saw', CHORD_S) for root, kind in PROGRESSION]
    return np.concatenate(parts)


def run_chord_experiment():
    audio = progression_audio()
    mag = stft_magnitude(audio, N_FFT, HOP)
    chroma = chroma_matrix(mag, N_FFT)
    starts = np.arange(mag.shape[1]) * HOP / SR
    ends = starts + N_FFT / SR
    chord_of_frame = np.minimum((starts // CHORD_S).astype(int), len(PROGRESSION) - 1)
    inside = ends <= (chord_of_frame + 1) * CHORD_S
    result = {'frames': int(inside.sum()), 'distinct_threshold': DISTINCT_DE, 'total_pairs': 276}
    for mapping in MAPPINGS:
        pal = palette(mapping)
        colours, labels = chord_colours(pal)
        lab = srgb_to_lab(colours)
        de = delta_e2000(lab[:, None, :], lab[None, :, :])
        upper = de[np.triu_indices(24, k=1)]
        true_index = np.array([labels.index(PROGRESSION[c]) for c in chord_of_frame])
        by_exponent = {}
        for exponent in SHARPEN:
            weights = (chroma / chroma.max(axis=0, keepdims=True)) ** exponent
            frame_lab = srgb_to_lab(mix_colour(weights, pal))
            distance = delta_e2000(frame_lab[:, None, :], lab[None, :, :])
            predicted = np.argmin(distance, axis=1)
            by_exponent[str(exponent)] = {'mean_delta': float(distance[np.arange(len(true_index)), true_index][inside].mean()), 'accuracy': float(np.mean(predicted[inside] == true_index[inside]))}
        result[mapping] = {'close_pairs': int((upper < DISTINCT_DE).sum()), 'min_pair': float(upper.min()), 'mean_pair': float(upper.mean()), 'by_exponent': by_exponent}
    return result


DEMO_TIMBRES = ('sine', 'saw', 'bright')
DEMO_AUDIO_DIR = RESULTS / 'audio'
DEMO_ANALYSIS_PATH = RESULTS / 'demo_analysis.json'
A4_ANALYSIS_PATH = RESULTS / 'a4_analysis.json'


def read_wav(path):
    with wave.open(str(path), 'rb') as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())

    if sample_width != 2:
        raise ValueError(f'Ожидался WAV с 16-битным звуком: {path}')

    audio = np.frombuffer(frames, dtype=np.int16).astype(float) / 32768.0

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    return audio, sample_rate


def analyze_demo_melodies():
    result = {
        'sample_rate': SR,
        'n_fft': N_FFT,
        'hop': HOP,
        'estimators': list(ESTIMATORS),
        'melodies': {}
    }

    print('Анализ музыкальных мелодий...')

    for timbre in DEMO_TIMBRES:
        filename = f'{timbre}_melody_5s.wav'
        path = DEMO_AUDIO_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f'Не найден аудиофайл: {path}')

        audio, sample_rate = read_wav(path)

        if sample_rate != SR:
            raise ValueError(
                f'Частота дискретизации {filename} '
                f'равна {sample_rate}, ожидалось {SR}'
            )

        magnitude = stft_magnitude(audio, N_FFT, HOP)
        times = (
            np.arange(magnitude.shape[1]) * HOP + N_FFT / 2.0
        ) / SR

        melody_result = {
            'audio_file': filename,
            'duration': len(audio) / SR,
            'frames': {}
        }

        for name, estimator in ESTIMATORS.items():
            estimates = []

            for frame_index in range(magnitude.shape[1]):
                spectrum = magnitude[:, frame_index]
                pitch_class = estimator(spectrum, N_FFT)

                estimates.append({
                    'time': float(times[frame_index]),
                    'pitch_class': int(pitch_class),
                    'note': PITCH_NAMES[pitch_class],
                    'note_ru': PITCH_NAMES_RU[pitch_class]
                })

            melody_result['frames'][name] = estimates

            print(
                f'{timbre}: {ESTIMATOR_RU[name]} — '
                f'{len(estimates)} кадров обработано'
            )

        result['melodies'][timbre] = melody_result

    RESULTS.mkdir(exist_ok=True)
    DEMO_ANALYSIS_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )

    print(f'\nРезультаты сохранены: {DEMO_ANALYSIS_PATH}')

    return result


def analyze_a4_demo():
    result = {
        'sample_rate': SR,
        'n_fft': N_FFT,
        'hop': HOP,
        'estimators': list(ESTIMATORS),
        'signals': {}
    }

    print('Анализ одиночных нот A4...')

    for timbre in DEMO_TIMBRES:
        filename = f'{timbre}_A4.wav'
        path = DEMO_AUDIO_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f'Не найден аудиофайл: {path}')

        audio, sample_rate = read_wav(path)

        if sample_rate != SR:
            raise ValueError(
                f'Частота дискретизации {filename} '
                f'равна {sample_rate}, ожидалось {SR}'
            )

        magnitude = stft_magnitude(audio, N_FFT, HOP)
        times = (
            np.arange(magnitude.shape[1]) * HOP + N_FFT / 2.0
        ) / SR

        signal_result = {
            'audio_file': filename,
            'duration': len(audio) / SR,
            'frames': {}
        }

        for name, estimator in ESTIMATORS.items():
            estimates = []

            for frame_index in range(magnitude.shape[1]):
                spectrum = magnitude[:, frame_index]
                pitch_class = estimator(spectrum, N_FFT)

                estimates.append({
                    'time': float(times[frame_index]),
                    'pitch_class': int(pitch_class),
                    'note': PITCH_NAMES[pitch_class],
                    'note_ru': PITCH_NAMES_RU[pitch_class]
                })

            signal_result['frames'][name] = estimates

            print(
                f'{timbre}: {ESTIMATOR_RU[name]} — '
                f'{len(estimates)} кадров обработано'
            )

        result['signals'][timbre] = signal_result

    RESULTS.mkdir(exist_ok=True)
    A4_ANALYSIS_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )

    print(f'\nРезультаты анализа сохранены: {A4_ANALYSIS_PATH}')

    return result


def run_all():
    RESULTS.mkdir(exist_ok=True)
    print('Запуск экспериментов...')
    print('1. Определение нот...')
    estimators = run_estimator_experiment()
    print('2. Сравнение цветовых палитр...')
    palettes = run_palette_experiment()
    print('3. Устойчивость цвета к шуму...')
    colour_noise = run_colour_noise_experiment()
    print('4. Влияние размера FFT-окна...')
    windows = run_window_experiment()
    print('5. Распознавание аккордов...')
    chords = run_chord_experiment()
    metrics = {'seed': SEED, 'sample_rate': SR, 'n_fft': N_FFT, 'hop': HOP, 'estimators': estimators, 'palettes': palettes, 'colour_noise': colour_noise, 'windows': windows, 'chords': chords}
    output = RESULTS / 'metrics.json'
    output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Результаты сохранены: {output}')
    return metrics


if __name__ == '__main__':
    run_all()
