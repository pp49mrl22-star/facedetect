import cv2
from deepface import DeepFace
import pyttsx3

# ตั้งค่าระบบเสียง
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # ความเร็วในการพูด

# เปิดกล้อง
cap = cv2.VideoCapture(0)

print("เริ่มตรวจจับอารมณ์...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        # วิเคราะห์อารมณ์จากใบหน้าใน frame
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        dominant_emotion = result[0]['dominant_emotion']
        emotion_score = result[0]['emotion'][dominant_emotion]

        # แสดงผลบนหน้าจอ
        text = f"{dominant_emotion.upper()} ({emotion_score:.2f}%)"
        cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        # พูดออกลำโพง
        engine.say(f"You look {dominant_emotion}")
        engine.runAndWait()

    except Exception as e:
        print("ไม่พบใบหน้าชัดเจน")

    # แสดงกล้อง
    cv2.imshow("Face Emotion Detection", frame)

    # กด q เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ปิดกล้องและหน้าต่าง
cap.release()
cv2.destroyAllWindows()
