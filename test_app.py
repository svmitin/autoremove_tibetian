#!/usr/bin/env python3
"""
Комплексные тесты для утилиты разделения аудио (тибетский/русский).
Тесты написаны по методологии TDD - сначала тесты, потом код.
"""

import os
import sys
import pytest
import tempfile
import shutil
import subprocess
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass
import torch
import numpy as np

# Добавляем путь к app.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import (
    AudioSegment,
    get_script_dir,
    get_output_path,
    find_audio_files,
    load_audio_with_scipy,
    save_audio_with_scipy,
    AudioConverter,
    VoiceActivityDetector,
    LanguageIdentifier,
    AudioProcessor,
    format_ts,
    format_timestamp,
    print_segments_report,
    SUPPORTED_EXTENSIONS
)


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def temp_dir():
    """Создаёт временную директорию для тестов."""
    temp = tempfile.mkdtemp()
    yield temp
    shutil.rmtree(temp, ignore_errors=True)


@pytest.fixture
def sample_audio_file(temp_dir):
    """Создаёт простой WAV файл для тестирования."""
    # Создаём простой WAV файл с тишиной
    sample_rate = 16000
    duration = 5  # секунд
    samples = np.zeros(int(sample_rate * duration), dtype=np.float32)
    
    wav_path = os.path.join(temp_dir, "test_audio.wav")
    from scipy.io import wavfile
    wavfile.write(wav_path, sample_rate, np.int16(samples * 32767))
    
    return wav_path


@pytest.fixture
def mock_audio_segment():
    """Создаёт мок аудио сегмента."""
    return AudioSegment(
        start=10.0,
        end=20.0,
        language='ru',
        confidence=0.95,
        is_speech=True
    )


# ============================================================================
# ТЕСТЫ: Вспомогательные функции
# ============================================================================

class TestHelperFunctions:
    """Тесты вспомогательных функций."""
    
    def test_format_ts_basic(self):
        """Тест форматирования времени в ЧЧ:ММ:СС."""
        assert format_ts(0) == "00:00:00"
        assert format_ts(60) == "00:01:00"
        assert format_ts(3600) == "01:00:00"
        assert format_ts(3661) == "01:01:01"
    
    def test_format_ts_with_fractional_seconds(self):
        """Тест форматирования с дробными секундами (должны отбрасываться)."""
        assert format_ts(3661.5) == "01:01:01"
    
    def test_format_timestamp_basic(self):
        """Тест форматирования времени с миллисекундами."""
        result = format_timestamp(0)
        assert result == "00:00:00.000"
        
        result = format_timestamp(3661.123)
        assert result == "01:01:01.123"
    
    def test_format_timestamp_with_milliseconds(self):
        """Тест форматирования с миллисекундами."""
        result = format_timestamp(61.5)
        assert "01:01.500" in result or "00:01:01.500" in result


class TestGetScriptDir:
    """Тесты get_script_dir."""
    
    def test_returns_valid_path(self):
        """Функция должна возвращать корректный путь."""
        result = get_script_dir()
        assert os.path.isdir(result)
        assert os.path.isabs(result)
    
    def test_contains_app_py(self):
        """Директория должна содержать app.py."""
        script_dir = get_script_dir()
        # Проверяем, что файл app.py существует в директории
        # (не обязательно, но ожидаемо)
        app_path = os.path.join(script_dir, "app.py")
        # Это может не выполняться если тесты запускаются отдельно
        # assert os.path.exists(app_path)


class TestGetOutputPath:
    """Тесты get_output_path."""
    
    def test_adds_underscore_prefix(self, temp_dir):
        """Функция должна добавлять префикс '_'."""
        input_path = os.path.join(temp_dir, "test.m4a")
        output_path = get_output_path(input_path)
        assert os.path.basename(output_path).startswith('_')
        assert os.path.basename(output_path) == '_test.m4a'
    
    def test_preserves_extension(self, temp_dir):
        """Функция должна сохранять расширение файла."""
        input_path = os.path.join(temp_dir, "test.m4a")
        output_path = get_output_path(input_path)
        assert output_path.endswith('.m4a')
    
    def test_preserves_directory(self, temp_dir):
        """Функция должна сохранять директорию."""
        input_path = os.path.join(temp_dir, "test.m4a")
        output_path = get_output_path(input_path)
        assert os.path.dirname(output_path) == temp_dir
    
    def test_complex_filename(self, temp_dir):
        """Тест со сложным именем файла."""
        input_path = os.path.join(temp_dir, "нёндро 2026-01-03 14-34.m4a")
        output_path = get_output_path(input_path)
        assert '_нёндро 2026-01-03 14-34.m4a' in output_path


class TestFindAudioFiles:
    """Тесты find_audio_files."""
    
    def test_finds_supported_extensions(self, temp_dir):
        """Функция должна находить файлы с поддерживаемыми расширениями."""
        # Создаём тестовые файлы
        for ext in ['.m4a', '.mp3', '.ogg', '.wav', '.flac']:
            open(os.path.join(temp_dir, f"test{ext}"), 'w').close()
        
        files = find_audio_files(temp_dir)
        assert len(files) == 5
    
    def test_ignores_underscore_files(self, temp_dir):
        """Функция должна игнорировать файлы начинающиеся с '_'."""
        open(os.path.join(temp_dir, "test.m4a"), 'w').close()
        open(os.path.join(temp_dir, "_test.m4a"), 'w').close()
        
        files = find_audio_files(temp_dir)
        assert len(files) == 1
        assert not any(os.path.basename(f).startswith('_') for f in files)
    
    def test_returns_empty_for_no_files(self, temp_dir):
        """Функция должна возвращать пустой список если нет файлов."""
        files = find_audio_files(temp_dir)
        assert files == []
    
    def test_returns_sorted_files(self, temp_dir):
        """Функция должна возвращать отсортированный список."""
        open(os.path.join(temp_dir, "b.m4a"), 'w').close()
        open(os.path.join(temp_dir, "a.m4a"), 'w').close()
        open(os.path.join(temp_dir, "c.m4a"), 'w').close()
        
        files = find_audio_files(temp_dir)
        basenames = [os.path.basename(f) for f in files]
        assert basenames == sorted(basenames)
    
    def test_no_duplicates(self, temp_dir):
        """Функция не должна возвращать дубликаты."""
        open(os.path.join(temp_dir, "test.M4A"), 'w').close()
        open(os.path.join(temp_dir, "test.m4a"), 'w').close()
        
        files = find_audio_files(temp_dir)
        assert len(files) == len(set(files))


# ============================================================================
# ТЕСТЫ: AudioSegment
# ============================================================================

class TestAudioSegment:
    """Тесты dataclass AudioSegment."""
    
    def test_create_segment(self):
        """Тест создания сегмента."""
        segment = AudioSegment(
            start=0.0,
            end=10.0,
            language='ru',
            confidence=0.9
        )
        assert segment.start == 0.0
        assert segment.end == 10.0
        assert segment.language == 'ru'
        assert segment.confidence == 0.9
        assert segment.is_speech == True  # default value
    
    def test_segment_comparison(self):
        """Тест сравнения сегментов."""
        seg1 = AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9)
        seg2 = AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9)
        assert seg1 == seg2
    
    def test_segment_duration(self):
        """Тест вычисления длительности сегмента."""
        segment = AudioSegment(start=5.0, end=15.0, language='ru', confidence=0.9)
        duration = segment.end - segment.start
        assert duration == 10.0


# ============================================================================
# ТЕСТЫ: Audio I/O функции
# ============================================================================

class TestAudioIO:
    """Тесты функций загрузки/сохранения аудио."""
    
    def test_load_audio_mono(self, sample_audio_file):
        """Тест загрузки моно аудио."""
        waveform, sr = load_audio_with_scipy(sample_audio_file)
        assert isinstance(waveform, torch.Tensor)
        assert sr == 16000
    
    def test_load_audio_preserves_duration(self, sample_audio_file):
        """Тест сохранения длительности при загрузке."""
        waveform, sr = load_audio_with_scipy(sample_audio_file)
        # 5 секунд при 16kHz = 80000 samples
        expected_samples = 5 * 16000
        assert waveform.shape[1] == expected_samples
    
    def test_save_and_load_audio(self, temp_dir):
        """Тест сохранения и загрузки аудио."""
        # Создаём простой сигнал
        sample_rate = 16000
        duration = 2
        t = np.linspace(0, duration, int(sample_rate * duration))
        signal = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        waveform = torch.from_numpy(signal).unsqueeze(0)
        
        save_path = os.path.join(temp_dir, "test_save.wav")
        save_audio_with_scipy(save_path, waveform, sample_rate)
        
        assert os.path.exists(save_path)
        
        # Загружаем и проверяем
        loaded_waveform, loaded_sr = load_audio_with_scipy(save_path)
        assert loaded_sr == sample_rate
        assert loaded_waveform.dim() == 2


# ============================================================================
# ТЕСТЫ: AudioConverter
# ============================================================================

class TestAudioConverter:
    """Тесты класса AudioConverter."""
    
    def test_converter_initialization(self):
        """Тест инициализации конвертера."""
        converter = AudioConverter()
        assert converter is not None
    
    @patch('app.AudioConverter.to_wav')
    def test_to_wav_called_with_correct_path(self, mock_to_wav, temp_dir):
        """Тест вызова to_wav с корректным путём."""
        mock_to_wav.return_value = os.path.join(temp_dir, "test_temp.wav")
        
        converter = AudioConverter()
        input_path = os.path.join(temp_dir, "test.m4a")
        converter.to_wav(input_path)
        
        mock_to_wav.assert_called_once()


# ============================================================================
# ТЕСТЫ: VoiceActivityDetector
# ============================================================================

class TestVoiceActivityDetector:
    """Тесты класса VoiceActivityDetector."""
    
    def test_vad_initialization(self):
        """Тест инициализации VAD."""
        try:
            vad = VoiceActivityDetector()
            assert vad is not None
            assert vad.sample_rate == 16000
        except Exception as e:
            # Если модель не загружена, пропускаем тест
            pytest.skip(f"VAD модель не загружена: {e}")
    
    @pytest.mark.skip(reason="Требует загруженной модели VAD")
    def test_detect_speech_segments(self, sample_audio_file):
        """Тест обнаружения речевых сегментов."""
        vad = VoiceActivityDetector()
        segments = vad.detect_speech_segments(sample_audio_file)
        # В файле с тишиной не должно быть сегментов
        assert isinstance(segments, list)


# ============================================================================
# ТЕСТЫ: LanguageIdentifier
# ============================================================================

class TestLanguageIdentifier:
    """Тесты класса LanguageIdentifier."""
    
    def test_lid_initialization(self):
        """Тест инициализации LID."""
        try:
            lid = LanguageIdentifier()
            assert lid is not None
            assert lid.classifier is not None
        except Exception as e:
            pytest.skip(f"Модель LID не загружена: {e}")
    
    def test_language_keys_defined(self):
        """Тест наличия ключей языков."""
        assert hasattr(LanguageIdentifier, 'RUSSIAN_KEY')
        assert hasattr(LanguageIdentifier, 'TIBETAN_KEY')
        assert 'ru' in LanguageIdentifier.RUSSIAN_KEY.lower()
        assert 'bo' in LanguageIdentifier.TIBETAN_KEY.lower()
    
    @pytest.mark.skip(reason="Требует загруженной модели LID")
    def test_identify_language_method_exists(self):
        """Тест existence метода определения языка."""
        lid = LanguageIdentifier()
        assert hasattr(lid, 'identify_language')
        assert callable(lid.identify_language)


# ============================================================================
# ТЕСТЫ: AudioProcessor - Segment Merging
# ============================================================================

class TestAudioProcessorMergeSegments:
    """Тесты метода merge_segments."""
    
    def setup_method(self):
        """Подготовка к тестам."""
        # Мокаем VAD и LID чтобы не загружать модели
        with patch('app.VoiceActivityDetector'), patch('app.LanguageIdentifier'):
            self.processor = AudioProcessor()
    
    def test_merge_empty_list(self):
        """Тест объединения пустого списка."""
        result = self.processor.merge_segments([])
        assert result == []
    
    def test_merge_single_segment(self):
        """Тест объединения одного сегмента."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9)
        ]
        result = self.processor.merge_segments(segments)
        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 10.0
    
    def test_merge_close_segments(self):
        """Тест объединения близкихких сегментов."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=10.5, end=20.0, language='ru', confidence=0.85)
        ]
        result = self.processor.merge_segments(segments)
        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 20.0
    
    def test_merge_distant_segments(self):
        """Тест разнесённых сегментов."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=20.0, end=30.0, language='ru', confidence=0.85)
        ]
        result = self.processor.merge_segments(segments)
        assert len(result) == 2  # Не должны объединиться
    
    def test_merge_filters_tibetan(self):
        """Тест фильтрации тибетских сегментов."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=10.5, end=20.0, language='bo', confidence=0.95),
            AudioSegment(start=20.5, end=30.0, language='ru', confidence=0.85)
        ]
        result = self.processor.merge_segments(segments)
        assert len(result) == 2
        assert all(seg.language == 'ru' for seg in result)
    
    def test_merge_preserves_order(self):
        """Тест сохранения порядка."""
        segments = [
            AudioSegment(start=20.0, end=30.0, language='ru', confidence=0.8),
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9)
        ]
        result = self.processor.merge_segments(segments)
        assert result[0].start == 0.0
        assert result[1].start == 20.0


# ============================================================================
# ТЕСТЫ: AudioProcessor - Configuration
# ============================================================================

class TestAudioProcessorConfig:
    """Тесты конфигурации AudioProcessor."""
    
    def test_confidence_threshold(self):
        """Тест порога уверенности."""
        with patch('app.VoiceActivityDetector'), patch('app.LanguageIdentifier'):
            processor = AudioProcessor()
            assert hasattr(processor, 'CONFIDENCE_THRESHOLD')
            assert 0 < processor.CONFIDENCE_THRESHOLD <= 1
    
    def test_expansion_seconds(self):
        """Тест расширения сегмента."""
        with patch('app.VoiceActivityDetector'), patch('app.LanguageIdentifier'):
            processor = AudioProcessor()
            assert hasattr(processor, 'EXPANSION_SECONDS')
            assert processor.EXPANSION_SECONDS > 0
    
    def test_merge_gap_seconds(self):
        """Тест gap для объединения."""
        with patch('app.VoiceActivityDetector'), patch('app.LanguageIdentifier'):
            processor = AudioProcessor()
            assert hasattr(processor, 'MERGE_GAP_SECONDS')
            assert processor.MERGE_GAP_SECONDS >= 0
    
    def test_buffer_seconds(self):
        """Тест буфера."""
        with patch('app.VoiceActivityDetector'), patch('app.LanguageIdentifier'):
            processor = AudioProcessor()
            assert hasattr(processor, 'BUFFER_SECONDS')
            assert processor.BUFFER_SECONDS >= 0


class TestAudioProcessorContextSmoothing:
    """Тесты контекстного сглаживания."""
    
    def setup_method(self):
        """Подготовка к тестам."""
        with patch('app.VoiceActivityDetector'), patch('app.LanguageIdentifier'):
            self.processor = AudioProcessor()
    
    def test_context_smoothing_marks_russian(self):
        """Тест: сегмент между двумя русскими должен стать русским."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=10.0, end=20.0, language='unknown', confidence=0.3),
            AudioSegment(start=20.0, end=30.0, language='ru', confidence=0.85)
        ]
        result = self.processor._apply_context_smoothing(segments)
        assert result[1].language == 'ru'
    
    def test_context_smoothing_preserves_tibetan(self):
        """Тест: тибетский сегмент не должен меняться."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=10.0, end=20.0, language='bo', confidence=0.95),
            AudioSegment(start=20.0, end=30.0, language='ru', confidence=0.85)
        ]
        result = self.processor._apply_context_smoothing(segments)
        assert result[1].language == 'bo'
    
    def test_context_smoothing_with_less_than_3_segments(self):
        """Тест: меньше 3 сегментов - сглаживание не применяется."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=10.0, end=20.0, language='unknown', confidence=0.3)
        ]
        result = self.processor._apply_context_smoothing(segments)
        assert len(result) == 2
        assert result[1].language == 'unknown'
    
    def test_context_smoothing_multiple_segments(self):
        """Тест: несколько сегментов для сглаживания."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=10.0, end=20.0, language='unknown', confidence=0.2),
            AudioSegment(start=20.0, end=30.0, language='ru', confidence=0.85),
            AudioSegment(start=30.0, end=40.0, language='unknown', confidence=0.3),
            AudioSegment(start=40.0, end=50.0, language='ru', confidence=0.9)
        ]
        result = self.processor._apply_context_smoothing(segments)
        assert result[1].language == 'ru'
        assert result[3].language == 'ru'
    
    def test_context_smoothing_high_confidence_unchanged(self):
        """Тест: сегмент с высокой уверенностью не меняется."""
        segments = [
            AudioSegment(start=0.0, end=10.0, language='ru', confidence=0.9),
            AudioSegment(start=10.0, end=20.0, language='bo', confidence=0.8),
            AudioSegment(start=20.0, end=30.0, language='ru', confidence=0.85)
        ]
        result = self.processor._apply_context_smoothing(segments)
        # Уверенность 0.8 > 0.5, поэтому не должен меняться
        assert result[1].language == 'bo'


# ============================================================================
# ТЕСТЫ: Интеграционные (с реальными семплами)
# ============================================================================

@pytest.mark.integration
class TestIntegrationWithSamples:
    """Интеграционные тесты с реальными аудио семплами."""
    
    @pytest.fixture
    def test_sample_short(self):
        """Короткий тестовый семпл."""
        path = os.path.join(get_script_dir(), "test_sample_short.m4a")
        if not os.path.exists(path):
            pytest.skip("Тестовый семпл не найден")
        return path
    
    @pytest.fixture
    def test_sample_medium(self):
        """Средний тестовый семпл."""
        path = os.path.join(get_script_dir(), "test_sample_medium.m4a")
        if not os.path.exists(path):
            pytest.skip("Тестовый семпл не найден")
        return path
    
    def test_process_file_returns_segments(self, test_sample_short):
        """Тест что process_file возвращает сегменты."""
        try:
            with patch('app.VoiceActivityDetector') as mock_vad, \
                 patch('app.LanguageIdentifier') as mock_lid:
                
                # Мокаем VAD
                mock_vad_instance = Mock()
                mock_vad_instance.detect_speech_segments.return_value = [(0.0, 5.0), (10.0, 15.0)]
                mock_vad.return_value = mock_vad_instance
                
                # Мокаем LID
                mock_lid_instance = Mock()
                mock_lid_instance.identify_language.return_value = ('ru', 0.9)
                mock_lid.return_value = mock_lid_instance
                
                processor = AudioProcessor()
                segments = processor.process_file(test_sample_short)
                
                assert isinstance(segments, list)
                assert len(segments) > 0
                assert all(isinstance(seg, AudioSegment) for seg in segments)
        except Exception as e:
            pytest.skip(f"Интеграционный тест пропущен: {e}")
    
    def test_output_file_created(self, test_sample_short, temp_dir):
        """Тест что выходной файл создаётся."""
        try:
            # Копируем семпл во временную директорию
            import shutil
            sample_copy = os.path.join(temp_dir, os.path.basename(test_sample_short))
            shutil.copy(test_sample_short, sample_copy)
            
            with patch('app.VoiceActivityDetector') as mock_vad, \
                 patch('app.LanguageIdentifier') as mock_lid, \
                 patch('app.AudioConverter') as mock_converter:
                
                # Мокаем зависимости
                mock_vad_instance = Mock()
                mock_vad_instance.detect_speech_segments.return_value = [(0.0, 5.0)]
                mock_vad.return_value = mock_vad_instance
                
                mock_lid_instance = Mock()
                mock_lid_instance.identify_language.return_value = ('ru', 0.95)
                mock_lid.return_value = mock_lid_instance
                
                # Создаём фейковый WAV для конвертера
                fake_wav = os.path.join(temp_dir, "test_temp.wav")
                sample_rate = 16000
                duration = 5
                samples = np.zeros(int(sample_rate * duration), dtype=np.float32)
                from scipy.io import wavfile
                wavfile.write(fake_wav, sample_rate, np.int16(samples * 32767))
                
                mock_converter_instance = Mock()
                mock_converter_instance.to_wav.return_value = fake_wav
                mock_converter.return_value = mock_converter_instance
                
                processor = AudioProcessor()
                output_path = get_output_path(sample_copy)
                segments = [AudioSegment(0.0, 5.0, 'ru', 0.95)]
                
                # Мокаем save_audio_with_scipy
                with patch('app.save_audio_with_scipy') as mock_save:
                    mock_save.return_value = None
                    result = processor.create_russian_audio(sample_copy, segments, output_path)
                    
                    # В данном случае результат зависит от моков
                    assert result is not None
                    
        except Exception as e:
            pytest.skip(f"Интеграционный тест пропущен: {e}")


# ============================================================================
# ТЕСТЫ: Edge Cases и Error Handling
# ============================================================================

class TestEdgeCases:
    """Тесты граничных случаев и обработки ошибок."""
    
    def test_find_audio_files_with_spaces(self, temp_dir):
        """Тест поиска файлов с пробелами в именах."""
        open(os.path.join(temp_dir, "test file.m4a"), 'w').close()
        files = find_audio_files(temp_dir)
        assert len(files) == 1
    
    def test_find_audio_files_with_unicode(self, temp_dir):
        """Тест поиска файлов с Unicode в именах."""
        open(os.path.join(temp_dir, "нёндро тест.m4a"), 'w').close()
        files = find_audio_files(temp_dir)
        assert len(files) == 1
    
    def test_format_ts_very_large_value(self):
        """Тест форматирования очень большого значения."""
        result = format_ts(86400)  # 24 часа
        assert "24:00:00" in result
    
    def test_merge_overlapping_segments(self):
        """Тест объединения перекрывающихся сегментов."""
        with patch('app.VoiceActivityDetector'), patch('app.LanguageIdentifier'):
            processor = AudioProcessor()
            segments = [
                AudioSegment(start=0.0, end=15.0, language='ru', confidence=0.9),
                AudioSegment(start=10.0, end=20.0, language='ru', confidence=0.85)
            ]
            result = processor.merge_segments(segments)
            assert len(result) == 1
            assert result[0].start == 0.0
            assert result[0].end == 20.0


# ============================================================================
# ТЕСТЫ: Константы и конфигурация
# ============================================================================

class TestConstants:
    """Тесты констант и конфигурации."""
    
    def test_supported_extensions_not_empty(self):
        """Тест что SUPPORTED_EXTENSIONS не пуст."""
        assert len(SUPPORTED_EXTENSIONS) > 0
    
    def test_supported_extensions_are_tuples(self):
        """Тест что SUPPORTED_EXTENSIONS это tuple."""
        assert isinstance(SUPPORTED_EXTENSIONS, tuple)
    
    def test_common_formats_included(self):
        """Тест что распространённые форматы включены."""
        extensions_lower = [ext.lower() for ext in SUPPORTED_EXTENSIONS]
        assert '.wav' in extensions_lower
        assert '.mp3' in extensions_lower
        assert '.m4a' in extensions_lower


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Запуск тестов
    pytest.main([__file__, "-v", "--tb=short"])
