#!/usr/bin/env python3
"""
Создаёт короткие аудио-семплы из основного файла для тестирования.
Извлекает несколько сегментов разной длины и содержания.
"""

import os
import subprocess
import sys

def extract_audio_segment(input_file, output_file, start_time, duration):
    """
    Извлекает сегмент аудио.
    
    :param input_file: Путь к входному файлу
    :param output_file: Путь к выходному файлу
    :param start_time: Время начала в секундах
    :param duration: Длительность в секундах
    """
    cmd = [
        'ffmpeg', '-y',
        '-i', input_file,
        '-ss', str(start_time),
        '-t', str(duration),
        '-c', 'copy',
        output_file
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"✓ Создан: {output_file} (старт: {start_time}с, длительность: {duration}с)")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Ошибка создания {output_file}: {e.stderr}")
        return False

def main():
    input_file = "нёндро 2026-01-03 14-34.m4a"
    
    if not os.path.exists(input_file):
        print(f"✗ Файл не найден: {input_file}")
        sys.exit(1)
    
    print(f"Создание семплов из: {input_file}\n")
    
    # Создаём несколько семплов из разных частей файла
    # Предполагаем, что в файле есть и тибетская, и русская речь
    samples = [
        # Короткий семпл (30 сек) - начало файла
        ("test_sample_short.m4a", 0, 30),
        
        # Средний семпл (2 мин) - середина файла  
        ("test_sample_medium.m4a", 1800, 120),
        
        # Длинный семпл (5 мин) - конец файла
        ("test_sample_long.m4a", 3600, 300),
    ]
    
    success_count = 0
    for output_file, start, duration in samples:
        if extract_audio_segment(input_file, output_file, start, duration):
            success_count += 1
    
    print(f"\n✓ Создано {success_count}/{len(samples)} семплов")
    print("\nСемплы готовы для тестирования!")

if __name__ == "__main__":
    main()
