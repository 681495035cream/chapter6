import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

CATS = ['shirt, blouse', 'top, t-shirt, sweatshirt', 'sweater', 'cardigan', 'jacket',
        'vest', 'pants', 'shorts', 'skirt', 'coat', 'dress', 'jumpsuit', 'cape',
        'glasses', 'hat', 'headband, head covering, hair accessory', 'tie', 'glove',
        'watch', 'belt', 'leg warmer', 'tights, stockings', 'sock', 'shoe',
        'bag, wallet', 'scarf', 'umbrella', 'hood', 'collar', 'lapel', 'epaulette',
        'sleeve', 'pocket', 'neckline', 'buckle', 'zipper', 'applique', 'bead', 'bow',
        'flower', 'fringe', 'ribbon', 'rivet', 'ruffle', 'sequin', 'tassel']

# 1. โหลดโมเดล (ครั้งแรกจะดาวน์โหลดจาก Hugging Face)
print("Loading model...")
processor = AutoImageProcessor.from_pretrained("valentinafeve/yolos-fashionpedia")
model = AutoModelForObjectDetection.from_pretrained("valentinafeve/yolos-fashionpedia")
model.eval()
print("Model loaded.")

# 2. เปิดกล้อง (CAP_DSHOW ช่วยให้เปิดกล้องบน Windows ได้เร็วและเสถียร)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("เปิดกล้องไม่ได้ ตรวจสอบสิทธิ์กล้องหรือลองเปลี่ยน 0 เป็น 1")

frame_count = 0
detections = []          # เก็บผลล่าสุดไว้วาดซ้ำในเฟรมที่ข้าม
PROCESS_EVERY = 5        # ตรวจจับทุก 5 เฟรม ช่วยให้ภาพไม่กระตุกบน CPU

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. ตรวจจับเฉพาะบางเฟรม
    if frame_count % PROCESS_EVERY == 0:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV ใช้ BGR โมเดลใช้ RGB
        inputs = processor(images=rgb_frame, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        results = processor.post_process_object_detection(
            outputs, threshold=0.7, target_sizes=[(frame.shape[0], frame.shape[1])]
        )[0]
        detections = [
            (list(map(int, box.tolist())), float(score), int(label))
            for box, score, label in zip(results["boxes"], results["scores"], results["labels"])
        ]
    frame_count += 1

    # 4. วาดกรอบและชื่อ
    for (x1, y1, x2, y2), score, label in detections:
        name = CATS[label] if label < len(CATS) else str(label)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{name}: {score:.2f}", (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("YOLOS Object Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):   # กด q เพื่อออก
        break

cap.release()
cv2.destroyAllWindows()