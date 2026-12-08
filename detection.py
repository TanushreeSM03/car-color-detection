
import cv2
from ultralytics import YOLO
from colour_detection import detect_car_colour

# Load YOLO26 Small model
model = YOLO("yolo26s.pt")


def process_image(image):

    # Convert RGB to BGR
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Improved detection settings
    results = model.predict(
        source=frame,
        imgsz=960,
        conf=0.20,
        iou=0.50,
        max_det=300,
        verbose=False
    )

    car_count = 0
    person_count = 0
    blue_car_count = 0
    other_car_count = 0

    colour_counts = {}

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Keep coordinates within image boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            # Car detection: COCO class ID 2
            if class_id == 2:

                car_crop = frame[y1:y2, x1:x2]

                if car_crop.size == 0:
                    continue

                car_count += 1

                car_colour = detect_car_colour(car_crop)

                colour_counts[car_colour] = (
                    colour_counts.get(car_colour, 0) + 1
                )

                # Red rectangle for blue cars
                if car_colour == "Blue":

                    rectangle_colour = (0, 0, 255)
                    blue_car_count += 1

                # Blue rectangle for all other cars
                else:

                    rectangle_colour = (255, 0, 0)
                    other_car_count += 1

                label = f"{car_colour} Car {confidence:.2f}"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    rectangle_colour,
                    3
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    rectangle_colour,
                    2
                )

            # Person detection: COCO class ID 0
            elif class_id == 0:

                person_count += 1

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Person {confidence:.2f}",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

    # Convert BGR back to RGB
    output = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    return (
        output,
        car_count,
        person_count,
        blue_car_count,
        other_car_count,
        colour_counts
    )
