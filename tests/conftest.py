#!/usr/bin/env python3
"""
Конфигурация pytest и общие fixtures для тестов.
Обеспечивает автоматическую очистку выходных файлов после тестов.
"""

import os
import pytest
import tempfile
import shutil
import glob


@pytest.fixture
def temp_dir():
    """
    Создаёт временную директорию для тестов.
    Автоматически удаляет её после завершения теста.
    """
    temp = tempfile.mkdtemp()
    yield temp
    # Автоматическая очистка после теста
    shutil.rmtree(temp, ignore_errors=True)


@pytest.fixture
def test_samples_dir():
    """
    Возвращает путь к директории с тестовыми семплами.
    Семплы не удаляются - они переиспользуются между тестами.
    """
    # Директория tests/ находится на уровень выше conftest.py
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    return tests_dir


@pytest.fixture
def test_sample_short(test_samples_dir):
    """
    Короткий тестовый семпл.
    """
    path = os.path.join(test_samples_dir, "test_sample_short.m4a")
    if not os.path.exists(path):
        pytest.skip("Тестовый семпл test_sample_short.m4a не найден")
    return path


@pytest.fixture
def test_sample_medium(test_samples_dir):
    """
    Средний тестовый семпл.
    """
    path = os.path.join(test_samples_dir, "test_sample_medium.m4a")
    if not os.path.exists(path):
        pytest.skip("Тестовый семпл test_sample_medium.m4a не найден")
    return path


@pytest.fixture
def test_sample_long(test_samples_dir):
    """
    Длинный тестовый семпл.
    """
    path = os.path.join(test_samples_dir, "test_sample_long.m4a")
    if not os.path.exists(path):
        pytest.skip("Тестовый семпл test_sample_long.m4a не найден")
    return path


@pytest.fixture
def cleanup_output_files():
    """
    Fixture для автоматической очистки выходных файлов после теста.
    Удаляет файлы начинающиеся с '_' (выходные файлы утилиты).
    """
    yield
    # После теста удаляем выходные файлы
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    patterns = [
        os.path.join(tests_dir, "_*"),
        os.path.join(tests_dir, "*.wav"),
        os.path.join(tests_dir, "log.txt"),
    ]
    
    for pattern in patterns:
        for filepath in glob.glob(pattern):
            try:
                if os.path.isfile(filepath):
                    os.remove(filepath)
            except Exception:
                pass  # Игнорируем ошибки удаления


@pytest.fixture
def sample_audio_file(temp_dir):
    """
    Создаёт простой WAV файл для тестирования во временной директории.
    Автоматически удаляется после теста.
    """
    import numpy as np
    from scipy.io import wavfile
    
    # Создаём простой WAV файл с тишиной
    sample_rate = 16000
    duration = 5  # секунд
    samples = np.zeros(int(sample_rate * duration), dtype=np.float32)
    
    wav_path = os.path.join(temp_dir, "test_audio.wav")
    wavfile.write(wav_path, sample_rate, np.int16(samples * 32767))
    
    return wav_path
