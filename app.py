#!/usr/bin/env python3
"""
Утилита для разделения аудио на русские и тибетские сегменты.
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


@dataclass
class AudioSegment:
    start: float
    end: float
    language: str
    confidence: float
    is_speech: bool = True


def load_audio_with_scipy(audio_path: str):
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
    data = waveform.squeeze().numpy()
    data = np.int16(data * 32767)
    wavfile.write(audio_path, sample_rate, data)


class AudioConverter:
    @staticmethod
    def m4a_to_wav(m4a_path: str) -> str:
        try:
            from pydub import AudioSegment as PydubAudio
        except ImportError:
            logger.error("pydub не установлен")
            raise
        wav_path = m4a_path.replace('.m4a', '_temp.wav')
        audio = PydubAudio.from_file(m4a_path, format='m4a')
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(wav_path, format='wav')
        logger.info(f"Конвертирован {m4a_path} -> {wav_path}")
        return wav_path


class VoiceActivityDetector:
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
            # Получаем индексы языков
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
            # prediction[0] = logits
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
        wav_path = converter.m4a_to_wav(audio_path)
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
                    logger.info(f"Сегмент {i}: расширен [{start:.1f}-{end:.1f}] -> [{expanded_start:.1f}-{expanded_end:.1f}], язык={lang}, confidence={conf_exp:.2f}")
            segment = AudioSegment(start=start, end=end, language=lang, confidence=confidence)
            segments.append(segment)
            logger.info(f"Сегмент {i}: [{start:.1f}s - {end:.1f}s] язык={lang}, confidence={confidence:.2f}")
        segments = self._contextual_smoothing(segments)
        if os.path.exists(wav_path):
            os.remove(wav_path)
        return segments
    
    def _contextual_smoothing(self, segments):
        if len(segments) < 3:
            return segments
        smoothed = []
        for i, seg in enumerate(segments):
            if seg.language == 'unknown' and seg.confidence < self.CONFIDENCE_THRESHOLD:
                prev_ru = i > 0 and segments[i-1].language == 'ru'
                next_ru = i < len(segments) - 1 and segments[i+1].language == 'ru'
                if prev_ru and next_ru:
                    seg.language = 'ru'
                    seg.confidence = 0.7
                    logger.info(f"Сегмент {i}: контекстное сглаживание -> русский ([{seg.start:.1f}s - {seg.end:.1f}s])")
            smoothed.append(seg)
        return smoothed
    
    def merge_segments(self, segments):
        ru_segments = [s for s in segments if s.language == 'ru' or (s.language == 'unknown' and s.confidence >= 0.7)]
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
                    confidence=min(current.confidence, next_seg.confidence), is_speech=True
                )
            else:
                merged.append(current)
                current = next_seg
        merged.append(current)
        logger.info(f"Объединено {len(ru_segments)} сегментов в {len(merged)}")
        return merged
    
    def create_russian_audio(self, audio_path: str, segments, output_path: str):
        converter = AudioConverter()
        wav_path = audio_path.replace('.m4a', '_process.wav')
        if not os.path.exists(wav_path):
            converter.m4a_to_wav(audio_path)
            temp_wav = audio_path.replace('.m4a', '_temp.wav')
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
            logger.info(f"Русский сегмент: [{start_with_buffer:.1f}s - {end_with_buffer:.1f}s]")
        if russian_parts:
            combined = torch.cat(russian_parts, dim=1)
            temp_wav = output_path.replace('.m4a', '.wav')
            save_audio_with_scipy(temp_wav, combined, sr)
            try:
                import subprocess
                subprocess.run(['ffmpeg', '-y', '-i', temp_wav, '-c:a', 'aac', '-b:a', '192k', output_path], check=True, capture_output=True, text=True)
                os.remove(temp_wav)
                logger.info(f"Сохранён файл: {output_path}")
                return True
            except subprocess.CalledProcessError as e:
                logger.error(f"FFmpeg ошибка: {e.stderr}")
                save_audio_with_scipy(output_path.replace('.m4a', '.wav'), combined, sr)
                logger.info(f"Сохранён как WAV: {output_path.replace('.m4a', '.wav')}")
                return True
        return False


def format_timestamp(seconds: float) -> str:
    td = timedelta(seconds=seconds)
    total = int(td.total_seconds())
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    ms = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def print_segments_report(segments, filename: str):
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
    logger.info("=" * 50)
    logger.info("Запуск утилиты разделения аудио (тибетский/русский)")
    logger.info("=" * 50)
    m4a_files = glob.glob("*.m4a")
    m4a_files = [f for f in m4a_files if not f.startswith('_')]
    if not m4a_files:
        logger.error("Не найдено M4A файлов в текущей директории")
        print("❌ Не найдено M4A файлов в текущей директории")
        print("Поместите .m4a файлы в папку с проектом и запустите снова")
        sys.exit(1)
    logger.info(f"Найдено файлов для обработки: {len(m4a_files)}")
    print(f"📁 Найдено файлов: {len(m4a_files)}")
    try:
        import subprocess
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        logger.info("FFmpeg доступен")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("FFmpeg не найден. Выходные файлы будут сохранены в WAV формате")
        print("⚠️ FFmpeg не найден. Выходные файлы будут сохранены в WAV формате")
    processor = AudioProcessor()
    for m4a_file in m4a_files:
        logger.info(f"\n{'='*50}")
        logger.info(f"Обработка файла: {m4a_file}")
        logger.info(f"{'='*50}")
        print(f"\n🎵 Обработка: {m4a_file}")
        try:
            segments = processor.process_file(m4a_file)
            print_segments_report(segments, m4a_file)
            output_name = '_' + m4a_file
            logger.info(f"Создание файла с русской речью: {output_name}")
            print(f"\n💾 Сохранение русской речи в: {output_name}")
            success = processor.create_russian_audio(m4a_file, segments, output_name)
            if success:
                print(f"✅ Успешно: {output_name}")
            else:
                print(f"⚠️ Не удалось создать файл (нет русских сегментов)")
        except Exception as e:
            logger.error(f"Ошибка обработки {m4a_file}: {e}", exc_info=True)
            print(f"❌ Ошибка: {e}")
            continue
    logger.info("\n" + "=" * 50)
    logger.info("Обработка завершена")
    logger.info("=" * 50)
    print("\n🎉 Обработка завершена!")


if __name__ == "__main__":
    main()
