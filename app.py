#!/usr/bin/env python3
"""
Утилита для разделения аудио на русские и тибетские сегменты.
Поддерживаемые форматы: m4a, mp3, ogg, wav, flac
"""

import os
import sys
import glob
import logging
import warnings
from dataclasses import dataclass
from datetime import timedelta

import torch
from scipy.io import wavfile
import numpy as np
from tqdm import tqdm

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('log.txt', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Поддерживаемые аудио форматы
SUPPORTED_EXTENSIONS = ('.m4a', '.mp3', '.ogg', '.wav', '.flac')


@dataclass
class AudioSegment:
    start: float
    end: float
    language: str
    confidence: float
    is_speech: bool = True


def get_script_dir() -> str:
    """Возвращает директорию, в которой находится app.py."""
    return os.path.dirname(os.path.abspath(__file__))


def get_output_path(input_path: str) -> str:
    """Формирует путь к выходному файлу с суффиксом '_'."""
    dirname = os.path.dirname(input_path)
    basename = os.path.basename(input_path)
    name, ext = os.path.splitext(basename)
    return os.path.join(dirname, '_' + name + ext)


def find_audio_files(directory: str) -> list:
    """Ищет все поддерживаемые аудиофайлы в указанной директории."""
    audio_files = []
    for ext in SUPPORTED_EXTENSIONS:
        pattern = os.path.join(directory, '*' + ext)
        audio_files.extend(glob.glob(pattern))
        pattern_upper = os.path.join(directory, '*' + ext.upper())
        audio_files.extend(glob.glob(pattern_upper))
    audio_files = sorted(set(audio_files))
    audio_files = [f for f in audio_files if not os.path.basename(f).startswith('_')]
    return audio_files


def load_audio_with_scipy(audio_path: str):
    """Загружает аудио файл через scipy."""
    sample_rate, data = wavfile.read(audio_path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128) / 128.0
    elif data.dtype == np.float64:
        data = data.astype(np.float32)
    waveform = torch.from_numpy(data)
    if waveform.dim() > 1:
        waveform = waveform.mean(dim=1, keepdim=True).t()
    else:
        waveform = waveform.unsqueeze(0)
    return waveform, sample_rate


def save_audio_with_scipy(audio_path: str, waveform: torch.Tensor, sample_rate: int):
    """Сохраняет аудио файл через scipy."""
    data = waveform.squeeze().numpy()
    data = np.int16(data * 32767)
    wavfile.write(audio_path, sample_rate, data)


class AudioConverter:
    """Конвертация аудио форматов в WAV 16kHz mono."""

    @staticmethod
    def to_wav(audio_path: str) -> str:
        try:
            from pydub import AudioSegment as PydubAudio
        except ImportError:
            logger.error("pydub не установлен")
            raise
        ext = os.path.splitext(audio_path)[1].lower().lstrip('.')
        if ext == 'flac':
            fmt = 'flac'
        elif ext == 'ogg':
            fmt = 'ogg'
        elif ext == 'mp3':
            fmt = 'mp3'
        elif ext == 'wav':
            fmt = 'wav'
        else:
            fmt = ext  # m4a и другие
        wav_path = audio_path.rsplit('.', 1)[0] + '_temp.wav'
        audio = PydubAudio.from_file(audio_path, format=fmt)
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(wav_path, format='wav')
        logger.info(f"Конвертирован {audio_path} -> {wav_path}")
        return wav_path


class VoiceActivityDetector:
    """VAD на основе Silero для выделения речевых сегментов."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True,
            verbose=False
        )
        self.get_speech_timestamps = self.utils[0]
        logger.info("Silero VAD модель загружена")

    def detect_speech_segments(self, audio_path: str, min_speech_duration_ms: int = 10000):
        waveform, sr = load_audio_with_scipy(audio_path)
        if sr != self.sample_rate:
            import torchaudio
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        speech_timestamps = self.get_speech_timestamps(
            waveform, self.model, sampling_rate=self.sample_rate,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=500,
            return_seconds=True
        )
        segments = [(ts['start'], ts['end']) for ts in speech_timestamps]
        logger.info(f"Найдено {len(segments)} речевых сегментов")
        return segments


class LanguageIdentifier:
    """Определение языка с помощью VoxLingua107."""
    RUSSIAN_KEY = 'ru: Russian'
    TIBETAN_KEY = 'bo: Tibetan'

    def __init__(self, model_dir: str = "pretrained_models"):
        self.model_dir = model_dir
        self.classifier = None
        self.ru_index = None
        self.bo_index = None
        self._load_model()

    def _load_model(self):
        try:
            from speechbrain.inference import EncoderClassifier
            logger.info("Загрузка модели VoxLingua107 для определения языка...")
            self.classifier = EncoderClassifier.from_hparams(
                source="speechbrain/lang-id-voxlingua107-ecapa",
                savedir=os.path.join(self.model_dir, "voxlingua107")
            )
            label_encoder = self.classifier.hparams.label_encoder
            self.ru_index = label_encoder.lab2ind.get(self.RUSSIAN_KEY)
            self.bo_index = label_encoder.lab2ind.get(self.TIBETAN_KEY)
            logger.info(f"Индексы языков - ru: {self.ru_index}, bo: {self.bo_index}")
            logger.info("Модель VoxLingua107 успешно загружена")
        except Exception as e:
            logger.error(f"Ошибка загрузки модели: {e}")
            raise RuntimeError(f"Не удалось загрузить модель LID: {e}")

    def identify_language(self, waveform: torch.Tensor, sample_rate: int = 16000):
        if self.classifier is None or self.ru_index is None:
            raise RuntimeError("Модель не загружена")
        if sample_rate != 16000:
            import torchaudio
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        try:
            prediction = self.classifier.classify_batch(waveform)
            logits = prediction[0][0]
            probs = torch.softmax(logits, dim=0)
            ru_prob = probs[self.ru_index].item()
            bo_prob = probs[self.bo_index].item()
            if ru_prob >= bo_prob:
                return 'ru', ru_prob
            else:
                return 'bo', bo_prob
        except Exception as e:
            logger.warning(f"Ошибка классификации: {e}")
            return 'unknown', 0.0


class AudioProcessor:
    """Основной процессор для обработки аудио файлов."""
    CONFIDENCE_THRESHOLD = 0.5
    EXPANSION_SECONDS = 5.0
    MERGE_GAP_SECONDS = 1.0
    BUFFER_SECONDS = 0.5

    def __init__(self):
        self.vad = VoiceActivityDetector()
        self.lid = LanguageIdentifier()

    def process_file(self, audio_path: str):
        logger.info(f"Начало обработки файла: {audio_path}")
        converter = AudioConverter()
        wav_path = converter.to_wav(audio_path)
        speech_segments = self.vad.detect_speech_segments(wav_path)
        waveform, sr = load_audio_with_scipy(wav_path)
        segments = []
        for i, (start, end) in enumerate(tqdm(speech_segments, desc="Определение языка")):
            start_sample = int(start * sr)
            end_sample = int(end * sr)
            segment_wave = waveform[:, start_sample:end_sample]
            lang, confidence = self.lid.identify_language(segment_wave, sr)
            if confidence < self.CONFIDENCE_THRESHOLD:
                expanded_start = max(0, start - self.EXPANSION_SECONDS)
                expanded_end = min(waveform.shape[1] / sr, end + self.EXPANSION_SECONDS)
                exp_start_sample = int(expanded_start * sr)
                exp_end_sample = int(expanded_end * sr)
                expanded_wave = waveform[:, exp_start_sample:exp_end_sample]
                lang_exp, conf_exp = self.lid.identify_language(expanded_wave, sr)
                if conf_exp >= self.CONFIDENCE_THRESHOLD:
                    lang = lang_exp
                    confidence = conf_exp
                    logger.info(f"Сегмент {i}: расширен [{format_ts(start)}-{format_ts(end)}] -> [{format_ts(expanded_start)}-{format_ts(expanded_end)}], язык={lang}, confidence={conf_exp:.2f}")
            segment = AudioSegment(start=start, end=end, language=lang, confidence=confidence)
            segments.append(segment)
            logger.info(f"Сегмент {i}: [{format_ts(start)} - {format_ts(end)}] язык={lang}, confidence={confidence:.2f}")
        
        # Применяем контекстное сглаживание: если соседние сегменты русские, средний тоже русский
        segments = self._apply_context_smoothing(segments)
        
        if os.path.exists(wav_path):
            os.remove(wav_path)
        return segments
    
    def _apply_context_smoothing(self, segments):
        """
        Контекстное сглаживание: если сегмент с низкой уверенностью окружён русскими сегментами,
        считаем его русским.
        """
        if len(segments) < 3:
            return segments
        
        smoothed = segments.copy()
        
        for i in range(1, len(segments) - 1):
            # Проверяем только сегменты с низкой уверенностью или неизвестным языком
            if segments[i].confidence < self.CONFIDENCE_THRESHOLD or segments[i].language == 'unknown':
                # Если предыдущий и следующий сегменты русские
                if segments[i-1].language == 'ru' and segments[i+1].language == 'ru':
                    smoothed[i] = AudioSegment(
                        start=segments[i].start,
                        end=segments[i].end,
                        language='ru',
                        confidence=segments[i].confidence,
                        is_speech=segments[i].is_speech
                    )
                    logger.info(f"Контекстное сглаживание: сегмент {i} изменён на 'ru' (окружён русскими сегментами)")
        
        return smoothed

    def merge_segments(self, segments):
        """Объединяет близкие русские сегменты."""
        ru_segments = [s for s in segments if s.language == 'ru']
        if not ru_segments:
            return []
        ru_segments.sort(key=lambda s: s.start)
        merged = []
        current = ru_segments[0]
        for next_seg in ru_segments[1:]:
            gap = next_seg.start - current.end
            if gap <= self.MERGE_GAP_SECONDS:
                current = AudioSegment(
                    start=current.start,
                    end=max(current.end, next_seg.end),
                    language='ru',
                    confidence=min(current.confidence, next_seg.confidence),
                    is_speech=True
                )
            else:
                merged.append(current)
                current = next_seg
        merged.append(current)
        logger.info(f"Объединено {len(ru_segments)} сегментов в {len(merged)}")
        return merged

    def create_russian_audio(self, audio_path: str, segments, output_path: str):
        """Создаёт аудио файл только с русскими сегментами."""
        converter = AudioConverter()
        wav_path = audio_path.rsplit('.', 1)[0] + '_process.wav'
        if not os.path.exists(wav_path):
            converter.to_wav(audio_path)
            temp_wav = audio_path.rsplit('.', 1)[0] + '_temp.wav'
            if os.path.exists(temp_wav):
                os.rename(temp_wav, wav_path)
        waveform, sr = load_audio_with_scipy(wav_path)
        merged_segments = self.merge_segments(segments)
        if not merged_segments:
            logger.warning("Не найдено русских сегментов для сохранения")
            return False
        russian_parts = []
        for seg in merged_segments:
            start_with_buffer = max(0, seg.start - self.BUFFER_SECONDS)
            end_with_buffer = min(waveform.shape[1] / sr, seg.end + self.BUFFER_SECONDS)
            start_sample = int(start_with_buffer * sr)
            end_sample = int(end_with_buffer * sr)
            part = waveform[:, start_sample:end_sample]
            russian_parts.append(part)
            logger.info(f"Русский сегмент: [{format_ts(start_with_buffer)} - {format_ts(end_with_buffer)}]")
        if russian_parts:
            combined = torch.cat(russian_parts, dim=1)
            output_ext = os.path.splitext(output_path)[1].lower()
            if output_ext == '.wav':
                save_audio_with_scipy(output_path, combined, sr)
                logger.info(f"Сохранён файл: {output_path}")
                return True
            else:
                temp_wav_out = output_path.rsplit('.', 1)[0] + '.wav'
                save_audio_with_scipy(temp_wav_out, combined, sr)
                try:
                    import subprocess
                    ext = os.path.splitext(output_path)[1].lower()
                    if ext == '.mp3':
                        cmd = ['ffmpeg', '-y', '-i', temp_wav_out, '-c:a', 'libmp3lame', '-b:a', '192k', output_path]
                    elif ext == '.ogg':
                        cmd = ['ffmpeg', '-y', '-i', temp_wav_out, '-c:a', 'libvorbis', '-b:a', '192k', output_path]
                    elif ext == '.flac':
                        cmd = ['ffmpeg', '-y', '-i', temp_wav_out, '-c:a', 'flac', output_path]
                    elif ext == '.m4a':
                        cmd = ['ffmpeg', '-y', '-i', temp_wav_out, '-c:a', 'aac', '-b:a', '192k', output_path]
                    else:
                        cmd = ['ffmpeg', '-y', '-i', temp_wav_out, '-c:a', 'aac', '-b:a', '192k', output_path]
                    subprocess.run(cmd, check=True, capture_output=True, text=True)
                    os.remove(temp_wav_out)
                    logger.info(f"Сохранён файл: {output_path}")
                    # Очищаем временный файл
                    if os.path.exists(wav_path):
                        os.remove(wav_path)
                        logger.info(f"Удалён временный файл: {wav_path}")
                    return True
                except subprocess.CalledProcessError as e:
                    logger.error(f"FFmpeg ошибка: {e.stderr}")
                    save_audio_with_scipy(output_path.rsplit('.', 1)[0] + '.wav', combined, sr)
                    logger.info(f"Сохранён как WAV: {output_path.rsplit('.', 1)[0] + '.wav'}")
                    # Очищаем временный файл даже при ошибке
                    if os.path.exists(wav_path):
                        os.remove(wav_path)
                        logger.info(f"Удалён временный файл: {wav_path}")
                    return True
        
        # Очищаем временный файл если дошли до сюда
        if os.path.exists(wav_path):
            os.remove(wav_path)
            logger.info(f"Удалён временный файл: {wav_path}")
        return False


def format_ts(seconds: float) -> str:
    """Форматирует секунды в ЧЧ:ММ:СС (для логов)."""
    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_timestamp(seconds: float) -> str:
    """Форматирует секунды в ЧЧ:ММ:СС.мс"""
    td = timedelta(seconds=seconds)
    total = int(td.total_seconds())
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    ms = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def print_segments_report(segments, filename: str):
    """Выводит отчёт о сегментах."""
    print("\n" + "=" * 70)
    print(f"ОТЧЁТ: {filename}")
    print("=" * 70)
    tibetan_segments = [s for s in segments if s.language == 'bo']
    russian_segments = [s for s in segments if s.language == 'ru']
    unknown_segments = [s for s in segments if s.language == 'unknown']
    print(f"\n📊 СТАТИСТИКА:")
    print(f"  Всего сегментов: {len(segments)}")
    print(f"  Тибетские: {len(tibetan_segments)}")
    print(f"  Русские: {len(russian_segments)}")
    print(f"  Неизвестные: {len(unknown_segments)}")
    if tibetan_segments:
        print(f"\n🇹🇼 ТИБЕТСКАЯ РЕЧЬ (диапазоны):")
        for i, seg in enumerate(tibetan_segments, 1):
            start = format_timestamp(seg.start)
            end = format_timestamp(seg.end)
            dur = seg.end - seg.start
            conf = seg.confidence * 100
            print(f"  {i}. {start} - {end} (длительность: {dur:.1f}с, уверенность: {conf:.0f}%)")
    if russian_segments:
        print(f"\n🇷🇺 РУССКАЯ РЕЧЬ (диапазоны):")
        for i, seg in enumerate(russian_segments, 1):
            start = format_timestamp(seg.start)
            end = format_timestamp(seg.end)
            dur = seg.end - seg.start
            conf = seg.confidence * 100
            print(f"  {i}. {start} - {end} (длительность: {dur:.1f}с, уверенность: {conf:.0f}%)")
    if unknown_segments:
        print(f"\n❓ НЕИЗВЕСТНЫЙ ЯЗЫК (диапазоны):")
        for i, seg in enumerate(unknown_segments, 1):
            start = format_timestamp(seg.start)
            end = format_timestamp(seg.end)
            dur = seg.end - seg.start
            conf = seg.confidence * 100
            print(f"  {i}. {start} - {end} (длительность: {dur:.1f}с, уверенность: {conf:.0f}%)")
    print("\n" + "=" * 70)


def main():
    """Точка входа."""
    logger.info("=" * 50)
    logger.info("Запуск утилиты разделения аудио (тибетский/русский)")
    logger.info("=" * 50)

    # Ищем аудиофайлы в директории скрипта, а не в текущей рабочей директории
    script_dir = get_script_dir()
    audio_files = find_audio_files(script_dir)

    if not audio_files:
        logger.error(f"Не найдено аудиофайлов в {script_dir}")
        print("❌ Не найдено аудиофайлов")
        print(f"Ожидается поиск файлов в: {script_dir}")
        print(f"Поддерживаемые форматы: {', '.join(SUPPORTED_EXTENSIONS)}")
        print("Поместите аудиофайлы в папку с app.py и запустите снова")
        sys.exit(1)

    logger.info(f"Найдено файлов для обработки: {len(audio_files)}")
    print(f"📁 Найдено файлов: {len(audio_files)}")
    print(f"📂 Директория: {script_dir}")

    try:
        import subprocess
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        logger.info("FFmpeg доступен")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("FFmpeg не найден. Выходные файлы будут сохранены в WAV формате")
        print("⚠️ FFmpeg не найден. Выходные файлы будут сохранены в WAV формате")

    processor = AudioProcessor()
    for audio_file in audio_files:
        logger.info(f"\n{'='*50}")
        logger.info(f"Обработка файла: {audio_file}")
        logger.info(f"{'='*50}")
        print(f"\n🎵 Обработка: {os.path.basename(audio_file)}")
        try:
            segments = processor.process_file(audio_file)
            print_segments_report(segments, os.path.basename(audio_file))
            output_path = get_output_path(audio_file)
            logger.info(f"Создание файла с русской речью: {output_path}")
            print(f"\n💾 Сохранение русской речи в: {os.path.basename(output_path)}")
            success = processor.create_russian_audio(audio_file, segments, output_path)
            if success:
                print(f"✅ Успешно: {os.path.basename(output_path)}")
            else:
                print(f"⚠️ Не удалось создать файл (нет русских сегментов)")
        except Exception as e:
            logger.error(f"Ошибка обработки {audio_file}: {e}", exc_info=True)
            print(f"❌ Ошибка: {e}")
            continue
    logger.info("\n" + "=" * 50)
    logger.info("Обработка завершена")
    logger.info("=" * 50)
    print("\n🎉 Обработка завершена!")


if __name__ == "__main__":
    main()
