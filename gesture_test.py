
import cv2
import time
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from huggingface_hub import hf_hub_download

# ジェスチャー認識モデルを取得
model_path = hf_hub_download(
    repo_id="litert-community/MediaPipe-GestureRecognizer",
    filename="gesture_recognizer.task"
)

# GestureRecognizerの設定
options = vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

# じゃんけんの手に対応させる
gesture_map = {
    "Closed_Fist": "ROCK",
    "Victory": "SCISSORS",
    "Open_Palm": "PAPER"
}

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("カメラを開けませんでした")

last_timestamp_ms = 0

try:
    with vision.GestureRecognizer.create_from_options(options) as recognizer:

        print("ジェスチャー認識を開始しました！")
        print("グー・チョキ・パーをカメラに向けてください。")
        print("qキーで終了します。")

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                print("映像を取得できませんでした")
                break

            # 左右反転
            frame = cv2.flip(frame, 1)

            # BGRからRGBへ変換
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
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

            # ジェスチャーを認識
            result = recognizer.recognize_for_video(
                mp_image, timestamp_ms
            )

            display_text = "Show your hand"

            if result.gestures and result.gestures[0]:
                top_gesture = result.gestures[0][0]

                name = top_gesture.category_name
                score = top_gesture.score

                hand_name = gesture_map.get(name, name)

                display_text = f"{hand_name} ({score:.2f})"

            # 認識結果を表示
            cv2.putText(
                frame,
                display_text,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("Janken Gesture Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("認識テストを終了しました")
