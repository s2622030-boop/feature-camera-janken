import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("カメラを開けませんでした")

print("カメラを起動しました。qキーで終了します。")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("映像を取得できませんでした")
            break

        cv2.imshow("Camera Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()