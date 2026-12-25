
import wave
import pyaudio
from pathlib import Path

audio_path = Path("media/audio/janken.wav")

# WAVファイルを開く
with wave.open(str(audio_path), "rb") as wf:
    p = pyaudio.PyAudio()

    stream = p.open(
        format=p.get_format_from_width(wf.getsampwidth()),
        channels=wf.getnchannels(),
        rate=wf.getframerate(),
        output=True
    )

    print("音声を再生します！")

    data = wf.readframes(1024)

    while data:
        stream.write(data)
        data = wf.readframes(1024)

    stream.stop_stream()
    stream.close()
    p.terminate()

print("再生が終了しました！")
