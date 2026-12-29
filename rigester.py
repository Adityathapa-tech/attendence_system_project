import cv2
import os
from playsound import playsound

# Create Folder
if not os.path.exists("faces"):
    os.makedirs("faces")

name = input("Enter User Name: ")

cam = cv2.VideoCapture(0)

while True:

    ret, frame = cam.read()

    cv2.putText(
        frame,
        "Press ENTER to Capture",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow(
        "Register Face",
        frame
    )

    key = cv2.waitKey(1)

    # ENTER KEY
    if key == 13:

        playsound("buzzer.mp3")

        path = f"faces/{name}.jpg"

        cv2.imwrite(path, frame)

        print(f"{name} Saved")

        break

    # QUIT
    if key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()