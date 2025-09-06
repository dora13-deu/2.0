# mask_editor.py
from PySide6.QtWidgets import QGraphicsView, QGraphicsScene
from PySide6.QtGui import QPixmap, QPainter, QImage, QPen, QColor
from PySide6.QtCore import Qt, QRectF
import numpy as np
import cv2

class MaskEditor(QGraphicsView):
    def __init__(self, image_np, mask_np, update_callback=None):
        super().__init__()
        self.scene = QGraphicsScene()
        self.setScene(self.scene)

        self.image_np = image_np
        self.mask_np = mask_np.copy()
        self.update_callback = update_callback  # функция для обновления метрик

        self.pen_color = 255
        self.drawing = False
        self.last_point = None

        self.update_display()

    def update_display(self):
        # Рисуем маску поверх оригинального изображения
        display = self.image_np.copy()
        contours, _ = cv2.findContours((self.mask_np > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(display, contours, -1, (0, 255, 0), 2)

        height, width, ch = display.shape
        bytes_per_line = ch * width
        qimg = QImage(display.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pix = QPixmap.fromImage(qimg)

        self.scene.clear()
        self.scene.addPixmap(pix)
        self.setSceneRect(QRectF(0, 0, width, height))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.last_point = event.position().toPoint()
        elif event.button() == Qt.RightButton:
            # Удаление маски по клику
            x, y = int(event.position().x()), int(event.position().y())
            mask_bin = (self.mask_np > 0).astype(np.uint8)
            contours, _ = cv2.findContours(mask_bin, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.pointPolygonTest(cnt, (x, y), False) >= 0:
                    cv2.drawContours(self.mask_np, [cnt], -1, 0, -1)
                    self.update_display()
                    self.recalculate()
                    break

    def mouseMoveEvent(self, event):
        if self.drawing:
            point = event.position().toPoint()
            cv2.line(self.mask_np, (self.last_point.x(), self.last_point.y()), (point.x(), point.y()), self.pen_color, 10)
            self.last_point = point
            self.update_display()

    def mouseReleaseEvent(self, event):
        self.drawing = False
        self.recalculate()

    def recalculate(self):
        from image_processor import calculate_area, count_parameters
        area = calculate_area(self.mask_np)
        konf, kern = count_parameters(self.mask_np)
        if self.update_callback:
            self.update_callback(area, konf, kern)
