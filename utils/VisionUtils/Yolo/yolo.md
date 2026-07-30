

https://docs.ultralytics.com/usage/python


```py
yolo = Yolo(YOLO_Type.YOLO26N)

results = yolo.forward("https://ultralytics.com/images/bus.jpg")

img = cv2.imread("image.jpg")

yolo = Yolo(YOLO_Type.YOLO26N)
results = yolo.forward(img)
```