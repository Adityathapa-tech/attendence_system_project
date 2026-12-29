import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime

# ================= FACE DETECTOR =================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# ================= LOAD DATASET =================
dataset = {}

print("Loading dataset...")

for person in os.listdir("faces"):

    person_path = os.path.join("faces", person)

    if not os.path.isdir(person_path):
        continue

    images = []

    for file in os.listdir(person_path):

        img_path = os.path.join(person_path, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (100, 100))

        images.append(img)

    if len(images) > 0:
        dataset[person] = images

print("Dataset Loaded")

# ================= EXCEL FILE =================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

file = os.path.join(BASE_DIR, "attendance.xlsx")

if not os.path.exists(file):

    df = pd.DataFrame(
        columns=["Name", "Date", "Time", "Status"]
    )

    df.to_excel(file, index=False)

# ================= FACE COMPARISON =================

def compare(img1, img2):

    # convert to grayscale
    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # normalize values
    img1 = img1.astype("float32") / 255.0
    img2 = img2.astype("float32") / 255.0

    # resize safety
    img1 = cv2.resize(img1, (100, 100))
    img2 = cv2.resize(img2, (100, 100))

    # difference score
    diff = np.mean(np.abs(img1 - img2))

    return diff

# ================= CAMERA =================
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Camera not working")
    exit()

marked = []

print("Attendance Started")
print("Press Q to Quit")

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

    # ================= FACE LOOP =================
    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(face, (100, 100))

        best_name = "Unknown"
        best_score = 9999

        # ================= MATCHING =================
        for person, images in dataset.items():

            scores = []

            for img in images:

                score = compare(face, img)

                scores.append(score)

            min_score = min(scores)

            if min_score < best_score:

                best_score = min_score
                best_name = person

        # ================= DRAW BOX =================
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # ================= KNOWN PERSON =================
        
        print("Detected:", best_name, "Score:", best_score)

        if best_score < 0.25:

            cv2.putText(
                frame,
                best_name,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )


            if best_name not in marked:

                now = datetime.now()

                current_date = now.strftime("%Y-%m-%d")

                current_time = now.strftime("%H:%M:%S")

                df = pd.read_excel(file)

                new_row = pd.DataFrame([{
                    "Name": best_name,
                    "Date": current_date,
                    "Time": current_time,
                    "Status": "Present"
                }])

                df = pd.concat(
                    [df, new_row],
                    ignore_index=True
                )

                df.to_excel(file, index=False)

                marked.append(best_name)

                print(best_name, "Marked Present")

        # ================= UNKNOWN PERSON =================
        else:

            cv2.putText(
                frame,
                "Unknown",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # ================= SCORE DISPLAY =================
        cv2.putText(
            frame,
            f"Score: {int(best_score)}",
            (x, y+h+25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    cv2.imshow("Attendance System", frame)

    # Quit
    if cv2.waitKey(1) == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
