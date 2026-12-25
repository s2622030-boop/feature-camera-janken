
import os
from pathlib import Path

import pyttsx3
from pydub import AudioSegment

# 音声の保存先
AUDIO_DIR = Path("media/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# 使用する日本語音声
VOICE_ID = "com.apple.eloquence.ja-JP.Grandma"

# 作成する音声
audio_texts = {
    "janken": "じゃんけん、ぽん！",
    "aiko": "あいこでしょ！",
    "win": "あなたの勝ち！",
    "lose": "あなたの負け！",
}

def generate_audio(name, text):
    engine = pyttsx3.init()

    voices = engine.getProperty("voices")
    selected_voice = next(
        (v for v in voices if v.id == VOICE_ID),
        None
    )

    if selected_voice is None:
        engine.stop()
        raise RuntimeError("指定した日本語音声が見つかりません")

    engine.setProperty("voice", selected_voice.id)
    engine.setProperty("rate", 150)
    engine.setProperty("volume", 0.9)

    aiff_path = AUDIO_DIR / f"{name}.aiff"
    wav_path = AUDIO_DIR / f"{name}.wav"

    try:
        # 音声をAIFF形式で保存
        engine.save_to_file(text, str(aiff_path))
        engine.runAndWait()
    finally:
        engine.stop()

    if not aiff_path.exists() or aiff_path.stat().st_size == 0:
        raise RuntimeError(f"{name}.aiff の作成に失敗しました")

    # AIFFからWAVへ変換
    sound = AudioSegment.from_file(
        str(aiff_path),
        format="aiff"
    )

    sound.export(str(wav_path), format="wav")

    # 一時AIFFファイルを削除
    os.remove(aiff_path)

    print(f"作成完了: {wav_path}")


def main():
    print("日本語音声を作成します！")

    for name, text in audio_texts.items():
        generate_audio(name, text)

    print("\nすべての音声ファイルが完成しました！")


if __name__ == "__main__":
    main()
