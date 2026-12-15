
import wave
from pathlib import Path

import numpy as np


SR = 22050
A4_HZ = 440.0
LOW_MIDI = 48
HIGH_MIDI = 83
ATTACK_S = 0.01
RELEASE_S = 0.02

TIMBRES = {
    "sine": (1.0,),
    "saw": tuple(1.0 / k for k in range(1, 9)),
    "bright": (0.6, 0.8, 1.0, 0.7, 0.5, 0.35, 0.25, 0.15),
}

TIMBRE_RU = {
    "sine": "Синусоидальный",
    "saw": "Пилообразный",
    "bright": "Яркий",
}

# Последовательность нот для демонстрационной мелодии:
# C4 -> D4 -> E4 -> G4 -> A4 -> G4 -> E4 -> D4 -> F4 -> C4
MELODY_MIDI = (60, 62, 64, 67, 69, 67, 64, 62, 65, 60)

MELODY_NOTE_DURATION = 0.5
MELODY_DURATION = len(MELODY_MIDI) * MELODY_NOTE_DURATION

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "results" / "audio"


def midi_to_freq(midi):
    return A4_HZ * 2.0 ** ((midi - 69) / 12.0)


def render_note(midi, timbre, duration=0.5, sr=SR):
    if timbre not in TIMBRES:
        raise ValueError(f"Неизвестный тембр: {timbre}")

    if duration <= 0:
        raise ValueError("Длительность должна быть положительной")

    n_samples = int(round(duration * sr))
    t = np.arange(n_samples) / sr
    f0 = midi_to_freq(midi)

    signal = np.zeros(n_samples, dtype=float)

    for harmonic, amplitude in enumerate(TIMBRES[timbre], start=1):
        frequency = f0 * harmonic

        if frequency >= sr / 2:
            continue

        signal += amplitude * np.sin(
            2.0 * np.pi * frequency * t
        )

    attack_samples = min(int(ATTACK_S * sr), n_samples)
    release_samples = min(int(RELEASE_S * sr), n_samples)

    envelope = np.ones(n_samples, dtype=float)

    if attack_samples > 0:
        envelope[:attack_samples] = (
            np.arange(attack_samples) / attack_samples
        )

    if release_samples > 0:
        envelope[-release_samples:] = (
            np.arange(release_samples, 0, -1) / release_samples
        )

    signal *= envelope

    peak = np.max(np.abs(signal))

    if peak > 0:
        signal /= peak

    return signal


def render_chord(midis, timbre, duration=1.0, sr=SR):
    if not midis:
        raise ValueError("В аккорде должна быть хотя бы одна нота")

    notes = [
        render_note(midi, timbre, duration, sr)
        for midi in midis
    ]

    signal = np.sum(notes, axis=0)
    peak = np.max(np.abs(signal))

    if peak > 0:
        signal /= peak

    return signal


def signal_bank():
    bank = {}

    for timbre in TIMBRES:
        for midi in range(LOW_MIDI, HIGH_MIDI + 1):
            bank[(midi, timbre)] = render_note(
                midi,
                timbre,
                duration=0.5,
                sr=SR,
            )

    return bank


def add_noise(x, snr_db, rng):
    x = np.asarray(x, dtype=float)

    signal_power = np.mean(x ** 2)

    if signal_power <= 0:
        return x.copy()

    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape)

    return x + noise


def render_melody(midis, timbre, note_duration=MELODY_NOTE_DURATION, sr=SR):
    if not midis:
        raise ValueError("Мелодия должна содержать хотя бы одну ноту")

    notes = [
        render_note(midi, timbre, duration=note_duration, sr=sr)
        for midi in midis
    ]

    return np.concatenate(notes)


def save_wav(path, samples, sr=SR):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    samples = np.clip(
        np.asarray(samples, dtype=float),
        -1.0,
        1.0,
    )

    pcm = np.round(samples * 32767).astype("<i2")

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm.tobytes())


def generate_melody_wavs():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    print("СОЗДАНИЕ ДЕМОНСТРАЦИОННОЙ МЕЛОДИИ")
    print(f"Количество нот: {len(MELODY_MIDI)}")
    print(f"Длительность одной ноты: {MELODY_NOTE_DURATION} с")
    print(f"Общая длительность: {MELODY_DURATION} с")
    print(f"Частота дискретизации: {SR} Гц")

    print("\nПоследовательность нот:")

    for midi in MELODY_MIDI:
        print(f"MIDI {midi}: {midi_to_freq(midi):.2f} Гц")

    print()

    for timbre in TIMBRES:
        audio = render_melody(
            MELODY_MIDI,
            timbre,
            note_duration=MELODY_NOTE_DURATION,
            sr=SR,
        )

        path = AUDIO_DIR / f"{timbre}_melody_5s.wav"
        save_wav(path, audio, SR)

        print(
            f"{TIMBRE_RU[timbre]}: {path.name} "
            f"({len(audio) / SR:.2f} с)"
        )

    print(f"\nWAV-файлы сохранены в: {AUDIO_DIR}")


if __name__ == "__main__":
    generate_melody_wavs()
