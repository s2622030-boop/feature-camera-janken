
from collections import Counter
from pathlib import Path
import random
import time
import wave

import cv2
import mediapipe as mp
import pyaudio
from huggingface_hub import hf_hub_download
from mediapipe.tasks.python import BaseOptions, vision


# =====================================
# 基本設定
# =====================================

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "media" / "audio"

AUDIO_FILES = {
    "janken": AUDIO_DIR / "janken.wav",
    "aiko": AUDIO_DIR / "aiko.wav",
    "win": AUDIO_DIR / "win.wav",
    "lose": AUDIO_DIR / "lose.wav",
}

# MediaPipeの認識名とじゃんけんの手を対応させる
GESTURE_TO_HAND = {
    "Closed_Fist": "グー",
    "Victory": "チョキ",
    "Open_Palm": "パー",
}

HANDS = ("グー", "チョキ", "パー")

# 勝利する組み合わせ
WINNING_COMBINATIONS = {
    ("グー", "チョキ"),
    ("チョキ", "パー"),
    ("パー", "グー"),
}

# 認識設定
CONFIDENCE_THRESHOLD = 0.60
CAPTURE_SECONDS = 2.5
MIN_VALID_FRAMES = 5
MIN_MAJORITY_RATIO = 0.55

AUDIO_CHUNK = 1024

MODEL_REPOSITORY = "litert-community/MediaPipe-GestureRecognizer"
MODEL_FILENAME = "gesture_recognizer.task"


# =====================================
# 音声ファイルの確認
# =====================================

def check_audio_files():
    missing_files = [
        path for path in AUDIO_FILES.values()
        if not path.is_file()
    ]

    if missing_files:
        print("必要な音声ファイルが見つかりません。")

        for path in missing_files:
            print(path)

        print("generate_audio.pyを先に実行してください。")
        return False

    return True


# =====================================
# WAV音声の再生
# =====================================

def play_audio(audio_name):
    audio_path = AUDIO_FILES[audio_name]

    audio = pyaudio.PyAudio()
    stream = None

    try:
        with wave.open(str(audio_path), "rb") as wav_file:

            stream = audio.open(
                format=audio.get_format_from_width(
                    wav_file.getsampwidth()
                ),
                channels=wav_file.getnchannels(),
                rate=wav_file.getframerate(),
                output=True,
                frames_per_buffer=AUDIO_CHUNK,
            )

            while True:
                data = wav_file.readframes(AUDIO_CHUNK)

                if not data:
                    break

                stream.write(data)

    finally:
        try:
            if stream is not None:
                try:
                    stream.stop_stream()
                finally:
                    stream.close()
        finally:
            audio.terminate()


# =====================================
# カウントダウン
# =====================================

def countdown():
    for number in (3, 2, 1):
        print(f" {number}...")
        time.sleep(0.7)


# =====================================
# カメラによる手の認識
# =====================================

def recognize_player_hand(recognizer, camera, last_timestamp_ms):

    votes = []

    # 古い映像を読み捨てる
    for _ in range(3):
        camera.read()

    end_time = time.monotonic() + CAPTURE_SECONDS

    while time.monotonic() < end_time:

        success, frame = camera.read()

        if not success:
            time.sleep(0.01)
            continue

        # BGRからRGBへ変換
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # タイムスタンプを単調増加させる
        timestamp_ms = int(time.monotonic() * 1000)

        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1

        last_timestamp_ms = timestamp_ms

        # ジェスチャー認識
        result = recognizer.recognize_for_video(
            mp_image,
            timestamp_ms
        )

        if not result.gestures or not result.gestures[0]:
            continue

        top_gesture = result.gestures[0][0]

        gesture_name = top_gesture.category_name
        confidence = float(top_gesture.score)

        hand_name = GESTURE_TO_HAND.get(gesture_name)

        if (
            hand_name is not None
            and confidence >= CONFIDENCE_THRESHOLD
        ):
            votes.append((hand_name, confidence))

    # 認識数が少なければ再挑戦
    if len(votes) < MIN_VALID_FRAMES:
        print("手を十分に認識できませんでした。")
        return None, last_timestamp_ms

    # 複数フレームの多数決
    counts = Counter(hand for hand, score in votes)

    selected_hand, selected_count = counts.most_common(1)[0]

    majority_ratio = selected_count / len(votes)

    if majority_ratio < MIN_MAJORITY_RATIO:
        print("手の形が安定していません。もう一度試してください。")
        return None, last_timestamp_ms

    selected_scores = [
        score for hand, score in votes
        if hand == selected_hand
    ]

    average_score = sum(selected_scores) / len(selected_scores)

    print(
        f"認識結果：{selected_hand} "
        f"（信頼度 {average_score:.2f}）"
    )

    return selected_hand, last_timestamp_ms


# =====================================
# 称号の判定
# =====================================

def get_title(tie_count):

    if tie_count == 0:
        return "一発勝負の達人"

    elif tie_count <= 2:
        return "粘りの勝負師"

    else:
        return "あいこ耐久王"


# =====================================
# メイン処理
# =====================================

def main():

    if not check_audio_files():
        return

    print("================================")
    print("       カメラじゃんけん")
    print("================================")

    print("カメラに手を向けてください。")
    print("映像ウィンドウは表示せずに認識します。")
    print("")

    # MediaPipeモデルの取得
    print("ジェスチャー認識モデルを確認しています...")

    model_path = hf_hub_download(
        repo_id=MODEL_REPOSITORY,
        filename=MODEL_FILENAME
    )

    # カメラを起動
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("カメラを開けませんでした")

    # GestureRecognizerの設定
    options = vision.GestureRecognizerOptions(
        base_options=BaseOptions(
            model_asset_path=model_path
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1
    )

    tie_count = 0
    last_timestamp_ms = 0

    try:

        with vision.GestureRecognizer.create_from_options(
            options
        ) as recognizer:

            while True:

                round_number = tie_count + 1

                print(f"\n--- 第{round_number}回戦 ---")

                print("カメラに手を見せる準備をしてください！")

                countdown()

                # 開始音声またはあいこの音声
                if tie_count == 0:
                    play_audio("janken")
                else:
                    play_audio("aiko")

                # プレイヤーの手を認識
                player_hand, last_timestamp_ms = recognize_player_hand(
                    recognizer,
                    camera,
                    last_timestamp_ms
                )

                # 認識失敗なら再挑戦
                if player_hand is None:
                    print("同じ回をもう一度行います。")
                    time.sleep(0.5)
                    continue

                # PCの手をランダムに決定
                computer_hand = random.choice(HANDS)

                print(f"\nあなた：{player_hand}")
                print(f"PC：{computer_hand}")

                # あいこの判定
                if player_hand == computer_hand:

                    tie_count += 1

                    print("\nあいこ！次の勝負に進みます。")

                    time.sleep(0.5)
                    continue

                # 勝ち負けの判定
                if (
                    player_hand,
                    computer_hand
                ) in WINNING_COMBINATIONS:

                    print("\nあなたの勝ち！")
                    play_audio("win")

                else:

                    print("\nあなたの負け！")
                    play_audio("lose")

                # 結果の表示
                print("\n================================")
                print(f"あいこの回数：{tie_count}回")
                print(f"称号：{get_title(tie_count)}")
                print("================================")

                break

    finally:
        camera.release()

    print("\nじゃんけんを終了しました！")
    print("遊んでくれてありがとう！")


if __name__ == "__main__":
    main()
