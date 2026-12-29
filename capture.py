import cv2
import os

# ================= FACE DETECTOR =================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# ================= NAME INPUT =================
name = input("Enter Person Name: ").strip()

if name == "":
    print("Name cannot be empty")
    exit()

# ================= FOLDER =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

folder = os.path.join(BASE_DIR, "faces", name)

os.makedirs(folder, exist_ok=True)

print("hello")
# ================= CAMERA =================
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Camera not working")
    exit()

count = 0

print("Press ENTER to capture")
print("Press Q to quit")

# ================= MAIN LOOP =================
while True:

    ret, frame = cam.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        1.3,
        5
    )

    face_img = None

    # ================= FACE DETECTION =================
    for (x, y, w, h) in faces:

        # GREEN BOX
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # FACE CROP
        face_img = frame[y:y+h, x:x+w]

    cv2.imshow("Capture Face", frame)

    key = cv2.waitKey(1) & 0xFF

    # ================= ENTER KEY =================
    if key == 13:

        if face_img is not None:

            count += 1

            face_img = cv2.resize(face_img, (100, 100))

            filename = f"{name}_{count}.jpg"

            path = os.path.join(folder, filename)

            success = cv2.imwrite(path, face_img)

            if success:
                print("Saved:", path)
            else:
                print("Failed to save image")

        else:
            print("No face detected")

    # ================= QUIT =================
    if key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
