import os
import sys
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QListWidget, QMessageBox, QTabWidget, QFrame,
    QSizePolicy, QSpacerItem, QGraphicsView, QGraphicsScene, QGraphicsEllipseItem,
    QGraphicsPolygonItem, QDialog, QSlider, QGraphicsPixmapItem, QTableWidget,
    QTableWidgetItem, QHeaderView
)
from PySide6.QtGui import (
    QPixmap, QImage, QCursor, QColor, QPalette, QPainter,
    QPen, QBrush, QPolygonF, QTransform, QPainterPath
)
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
import torch
from image_processor import load_model, process_image, draw_colony_outline, save_results, save_results_to_excel


class ControlPoint(QGraphicsEllipseItem):
    def __init__(self, x, y, radius, parent_polygon=None, scale_factor=1.0):
        # Slightly bigger dots
        super().__init__(-radius, -radius, radius * 2, radius * 2)
        self.setPos(x, y)
        self.setBrush(QColor(255, 0, 0, 200))
        self.setPen(QPen(Qt.black, 1))
        self.setFlag(QGraphicsEllipseItem.ItemIsMovable, True)
        self.setFlag(QGraphicsEllipseItem.ItemSendsGeometryChanges, True)
        self.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations, True)
        self.radius = radius
        self.parent_polygon = parent_polygon
        self.setZValue(10)
        self.last_pos = self.pos()
        self.scale_factor = scale_factor

    def mousePressEvent(self, event):
        self.last_pos = self.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        # Get the new position in scene coordinates
        new_pos = self.mapToParent(event.pos())
        # Snap to integer coordinates for smooth movement
        snapped_pos = QPointF(round(new_pos.x()), round(new_pos.y()))
        self.setPos(snapped_pos)
        if self.parent_polygon:
            self.parent_polygon.update_polygon()

    def mouseReleaseEvent(self, event):
        if self.pos() != self.last_pos and self.parent_polygon and hasattr(self.parent_polygon, 'scene'):
            self.parent_polygon.scene().record_control_point_move(self)
        super().mouseReleaseEvent(event)


class MaskPolygon(QGraphicsPolygonItem):
    def __init__(self, polygon=QPolygonF(), parent=None, scale_factor=1.0):
        super().__init__(polygon, parent)
        # Smoother and slightly thicker green lines
        self.setPen(QPen(QColor(0, 255, 0), 3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        self.setBrush(QBrush(QColor(0, 255, 0, 80)))
        self.control_points = []
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsPolygonItem.ItemIsSelectable, True)
        self.setFlag(QGraphicsPolygonItem.ItemIsFocusable, True)
        self.setFlag(QGraphicsPolygonItem.ItemSendsGeometryChanges, True)
        self.setZValue(1)
        self.scale_factor = scale_factor

    def hoverEnterEvent(self, event):
        self.setPen(QPen(QColor(255, 255, 0), 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.setPen(QPen(QColor(0, 255, 0), 3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        super().hoverLeaveEvent(event)

    def add_control_point(self, point: QPointF):
        # Only add point if it's not too close to existing points
        min_distance = 10 * self.scale_factor
        for cp in self.control_points:
            if (cp.pos() - point).manhattanLength() < min_distance:
                return None

        # Slightly bigger control points
        cp = ControlPoint(point.x(), point.y(), 6 * self.scale_factor, self, self.scale_factor)
        if self.scene():
            self.scene().addItem(cp)
        self.control_points.append(cp)
        return cp

    def update_polygon(self):
        if len(self.control_points) < 3:
            return
        points = [cp.pos() for cp in self.control_points]
        self.setPolygon(QPolygonF(points))

    def get_points(self):
        return [(cp.pos().x(), cp.pos().y()) for cp in self.control_points]

    def get_original_points(self):
        # Convert points back to original image coordinates
        return [(cp.pos().x() / self.scale_factor, cp.pos().y() / self.scale_factor) for cp in self.control_points]


class StatisticsTab(QWidget):
    def __init__(self, stats_df, parent=None):
        super().__init__(parent)
        self.stats_df = stats_df
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        title = QLabel("Statistical Analysis Results")
        title.setStyleSheet("font-size: 16pt; font-weight: bold;")
        layout.addWidget(title)

        # Create table
        self.table = QTableWidget()
        self.table.setRowCount(len(self.stats_df))
        self.table.setColumnCount(len(self.stats_df.columns))

        # Set headers
        self.table.setHorizontalHeaderLabels(self.stats_df.columns.tolist())

        # Populate table
        for i, row in self.stats_df.iterrows():
            for j, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                self.table.setItem(i, j, item)

        # Resize columns to content
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        layout.addWidget(self.table)
        self.setLayout(layout)


class MaskEditor(QDialog):
    def __init__(self, original_image, initial_mask, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Mask Editor - Confluencer")
        self.resize(1000, 800)
        self.setModal(True)

        self.original_image = original_image
        self.initial_mask = initial_mask
        self.mask_polygons = []
        self.undo_stack = []
        self.zoom_factor = 1.0
        self.selected_polygon = None
        self.last_action = None
        self.last_moved_point = None
        self.is_drawing = False
        self.preview_point = None

        # Calculate scaling factor to fit image in editor
        self.original_height, self.original_width = original_image.shape[:2]
        self.scale_factor = min(800 / self.original_width, 600 / self.original_height)
        self.scaled_width = int(self.original_width * self.scale_factor)
        self.scaled_height = int(self.original_height * self.scale_factor)

        # Create scaled version of the image for editing
        self.scaled_image = cv2.resize(original_image, (self.scaled_width, self.scaled_height))

        # Scale the initial mask if provided
        if initial_mask is not None:
            self.scaled_initial_mask = cv2.resize(
                initial_mask, (self.scaled_width, self.scaled_height),
                interpolation=cv2.INTER_NEAREST
            )
        else:
            self.scaled_initial_mask = None

        self.init_ui()
        self.center_window()
        self.load_initial_mask()

    def center_window(self):
        screen = QApplication.primaryScreen().geometry()
        x = (screen.width() - self.width()) // 2
        y = (screen.height() - self.height()) // 2
        self.move(x, y)

    def init_ui(self):
        layout = QVBoxLayout()

        # Toolbar with mode buttons
        toolbar = QHBoxLayout()
        self.btn_add = QPushButton("Add Mask")
        self.btn_add.setCheckable(True)
        self.btn_add.clicked.connect(lambda: self.set_mode('add'))
        toolbar.addWidget(self.btn_add)

        self.btn_edit = QPushButton("Edit Mask")
        self.btn_edit.setCheckable(True)
        self.btn_edit.clicked.connect(lambda: self.set_mode('edit'))
        toolbar.addWidget(self.btn_edit)

        self.btn_delete = QPushButton("Delete Mask")
        self.btn_delete.setCheckable(True)
        self.btn_delete.clicked.connect(lambda: self.set_mode('delete'))
        toolbar.addWidget(self.btn_delete)

        self.btn_undo = QPushButton("Undo")
        self.btn_undo.clicked.connect(self.undo_action)
        toolbar.addWidget(self.btn_undo)

        # Zoom controls
        self.zoom_label = QLabel("Zoom: 100%")
        toolbar.addWidget(self.zoom_label)

        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setMinimum(25)
        self.zoom_slider.setMaximum(400)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.set_zoom)
        toolbar.addWidget(self.zoom_slider)

        self.btn_save = QPushButton("Save & Close")
        self.btn_save.clicked.connect(self.save_and_close)
        toolbar.addWidget(self.btn_save)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.close)
        toolbar.addWidget(self.btn_cancel)

        layout.addLayout(toolbar)

        # Graphics view and scene
        self.scene = QGraphicsScene()
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.Antialiasing)
        self.view.setMouseTracking(True)
        self.view.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.view.setDragMode(QGraphicsView.NoDrag)
        self.view.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)

        # Show scaled image
        height, width, _ = self.scaled_image.shape
        bytes_per_line = 3 * width
        qimg = QImage(self.scaled_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.image_item = self.scene.addPixmap(pixmap)
        self.scene.setSceneRect(QRectF(pixmap.rect()))

        layout.addWidget(self.view)
        self.setLayout(layout)

        # State variables
        self.current_polygon = None
        self.current_points = []
        self.editing_mode = None
        self.set_mode('edit')

    def record_control_point_move(self, control_point):
        """Record a control point movement for undo"""
        if self.last_action != 'move_point' or self.last_moved_point != control_point:
            self.save_state('move_point')
            self.last_moved_point = control_point
        self.last_action = 'move_point'

    def save_state(self, action_type):
        """Save current state with action type"""
        state = {
            'action': action_type,
            'polygons': [poly.get_points() for poly in self.mask_polygons],
            'current_polygon': self.current_polygon.get_points() if self.current_polygon else None
        }
        self.undo_stack.append(state)

    def undo_action(self):
        if not self.undo_stack:
            return

        # Get the last action
        last_state = self.undo_stack.pop()

        # Clear current polygons
        for poly in self.mask_polygons[:]:
            for cp in poly.control_points:
                self.scene.removeItem(cp)
            self.scene.removeItem(poly)
            self.mask_polygons.remove(poly)

        # Clear current polygon if exists
        if self.current_polygon:
            for cp in self.current_polygon.control_points:
                self.scene.removeItem(cp)
            self.scene.removeItem(self.current_polygon)
            self.current_polygon = None
            self.current_points = []

        # Restore previous state
        for points in last_state['polygons']:
            if len(points) < 3:
                continue
            polygon = QPolygonF([QPointF(x, y) for x, y in points])
            mask_poly = MaskPolygon(polygon, scale_factor=self.scale_factor)
            self.scene.addItem(mask_poly)
            self.mask_polygons.append(mask_poly)
            for x, y in points:
                mask_poly.add_control_point(QPointF(x, y))
            mask_poly.update_polygon()

        # Restore current polygon if it existed
        if last_state['current_polygon']:
            points = last_state['current_polygon']
            polygon = QPolygonF([QPointF(x, y) for x, y in points])
            self.current_polygon = MaskPolygon(polygon, scale_factor=self.scale_factor)
            self.scene.addItem(self.current_polygon)
            self.mask_polygons.append(self.current_polygon)
            self.current_points = [QPointF(x, y) for x, y in points]
            for x, y in points:
                self.current_polygon.add_control_point(QPointF(x, y))
            self.current_polygon.update_polygon()

    def set_zoom(self, value):
        self.zoom_factor = value / 100.0
        self.zoom_label.setText(f"Zoom: {value}%")
        transform = QTransform()
        transform.scale(self.zoom_factor, self.zoom_factor)
        self.view.setTransform(transform)

    def set_mode(self, mode):
        self.editing_mode = mode
        self.btn_add.setChecked(mode == 'add')
        self.btn_edit.setChecked(mode == 'edit')
        self.btn_delete.setChecked(mode == 'delete')

        if mode == 'add':
            self.view.setCursor(Qt.CrossCursor)
            self.view.setDragMode(QGraphicsView.NoDrag)
            self.is_drawing = False
        elif mode == 'edit':
            self.view.setCursor(Qt.PointingHandCursor)
            self.view.setDragMode(QGraphicsView.NoDrag)
        elif mode == 'delete':
            self.view.setCursor(Qt.ArrowCursor)
            self.view.setDragMode(QGraphicsView.RubberBandDrag)

    def load_initial_mask(self):
        if self.scaled_initial_mask is None:
            return

        binary_mask = (self.scaled_initial_mask > 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            epsilon = 0.005 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            polygon = QPolygonF()
            for point in approx:
                polygon.append(QPointF(float(point[0][0]), float(point[0][1])))

            if polygon.size() > 2:
                mask_poly = MaskPolygon(polygon, scale_factor=self.scale_factor)
                self.scene.addItem(mask_poly)
                self.mask_polygons.append(mask_poly)
                for i in range(polygon.size()):
                    point = polygon.at(i)
                    mask_poly.add_control_point(point)
                mask_poly.update_polygon()

        self.save_state('initial_load')

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return

        scene_pos = self.view.mapToScene(event.pos())
        # Snap to integer coordinates for precise placement
        snapped_pos = QPointF(round(scene_pos.x()), round(scene_pos.y()))

        if self.editing_mode == 'add':
            if not self.current_polygon:
                # Start new polygon
                self.save_state('add_polygon')
                self.current_points = [snapped_pos]
                polygon = QPolygonF(self.current_points)
                self.current_polygon = MaskPolygon(polygon, scale_factor=self.scale_factor)
                self.scene.addItem(self.current_polygon)
                self.mask_polygons.append(self.current_polygon)
                self.current_polygon.add_control_point(snapped_pos)
                self.is_drawing = True
            else:
                # Add point exactly where clicked
                self.save_state('add_point')
                self.current_points.append(snapped_pos)
                added_point = self.current_polygon.add_control_point(snapped_pos)
                if added_point:  # Only update if point was actually added
                    self.current_polygon.update_polygon()

                    # Check if clicked near first point to close polygon
                    if len(self.current_points) >= 3:
                        first_point = self.current_points[0]
                        last_point = self.current_points[-1]
                        dist = (last_point - first_point).manhattanLength()
                        if dist < 15:
                            # Snap last control point to first
                            last_cp = self.current_polygon.control_points[-1]
                            last_cp.setPos(first_point)
                            self.current_polygon.update_polygon()
                            self.current_polygon = None
                            self.current_points = []
                            self.is_drawing = False
                            self.set_mode('edit')

        elif self.editing_mode == 'delete':
            # Clear previous selection
            for poly in self.mask_polygons:
                poly.setSelected(False)

            # Select the clicked polygon
            items = self.scene.items(snapped_pos)
            for item in items:
                if isinstance(item, MaskPolygon):
                    item.setSelected(True)
                    self.selected_polygon = item
                    break

    def mouseMoveEvent(self, event):
        if self.editing_mode == 'add' and self.is_drawing and self.current_polygon:
            scene_pos = self.view.mapToScene(event.pos())
            snapped_pos = QPointF(round(scene_pos.x()), round(scene_pos.y()))

            # Update preview line
            if len(self.current_points) > 0:
                preview_points = self.current_points + [snapped_pos]
                self.current_polygon.setPolygon(QPolygonF(preview_points))

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.editing_mode == 'delete' and event.button() == Qt.LeftButton:
            # Delete all selected polygons
            deleted_polygons = []
            for item in self.scene.selectedItems():
                if isinstance(item, MaskPolygon):
                    deleted_polygons.append(item.get_points())
                    for cp in item.control_points:
                        self.scene.removeItem(cp)
                    self.scene.removeItem(item)
                    self.mask_polygons.remove(item)

            if deleted_polygons:
                self.save_state('delete_polygon')
        elif self.editing_mode == 'add':
            pass  # Handled in mousePressEvent

    def save_and_close(self):
        # Create mask at original resolution
        mask = np.zeros((self.original_height, self.original_width), dtype=np.uint8)

        # Fill polygons at original resolution
        for poly in self.mask_polygons:
            # Convert points back to original coordinates
            original_points = [(int(x / self.scale_factor), int(y / self.scale_factor))
                              for x, y in poly.get_points()]
            if len(original_points) < 3:
                continue
            pts = np.array(original_points, np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 255)

        self.current_mask = mask
        self.accept()

    def get_result_mask(self):
        return self.current_mask

    def closeEvent(self, event):
        reply = QMessageBox.question(
            self, 'Unsaved Changes',
            "You have unsaved changes. Are you sure you want to quit?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save
        )

        if reply == QMessageBox.Save:
            self.save_and_close()
            event.accept()
        elif reply == QMessageBox.Discard:
            event.accept()
        else:
            event.ignore()



class ConfluencerApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Confluencer")
        self.resize(1200, 800)
        self.setAcceptDrops(True)

        palette = self.palette()
        palette.setColor(QPalette.Window, QColor(240, 248, 255))
        self.setPalette(palette)

        self.model = load_model()
        self.selected_files = []
        self.results = {}
        self.current_mask = None
        self.current_file = None
        self.stats_df = None

        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout()

        # Left panel
        left_panel = QFrame()
        left_panel.setFrameShape(QFrame.StyledPanel)
        left_panel.setFixedWidth(300)
        left_layout = QVBoxLayout()

        self.label_info = QLabel("Select images or drag them here (max 20)")
        left_layout.addWidget(self.label_info)

        self.button_select = QPushButton("Select Files")
        self.button_select.clicked.connect(self.select_files)
        left_layout.addWidget(self.button_select)

        self.button_remove = QPushButton("Remove Selected")
        self.button_remove.clicked.connect(self.remove_files)
        left_layout.addWidget(self.button_remove)

        self.button_run = QPushButton("Analyze")
        self.button_run.clicked.connect(self.run_analysis)
        left_layout.addWidget(self.button_run)

        self.button_edit = QPushButton("Edit Mask")
        self.button_edit.clicked.connect(self.open_mask_editor)
        left_layout.addWidget(self.button_edit)

        self.button_save = QPushButton("Save All Results")
        self.button_save.clicked.connect(self.save_all_results)
        left_layout.addWidget(self.button_save)

        self.image_list = QListWidget()
        self.image_list.setSelectionMode(QListWidget.MultiSelection)
        left_layout.addWidget(self.image_list)

        left_panel.setLayout(left_layout)
        main_layout.addWidget(left_panel)

        # Right panel
        right_panel = QFrame()
        right_panel.setFrameShape(QFrame.StyledPanel)
        right_layout = QVBoxLayout()

        self.tab_widget = QTabWidget()
        self.tab_widget.setTabPosition(QTabWidget.North)
        self.tab_widget.setMovable(True)
        right_layout.addWidget(self.tab_widget)

        right_panel.setLayout(right_layout)
        main_layout.addWidget(right_panel)

        self.setLayout(main_layout)

    def select_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Images", "",
                                                "Images (*.png *.jpg *.jpeg *.tif *.bmp)")
        if files:
            # Limit to 20 files
            if len(files) > 20:
                QMessageBox.warning(self, "Warning", "Maximum 20 images can be selected at once.")
                files = files[:20]
            self.add_files(files)

    def add_files(self, files):
        for file in files:
            if file.lower().endswith(
                    ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')) and file not in self.selected_files:
                self.selected_files.append(file)
                self.image_list.addItem(os.path.basename(file))
        self.update_tabs()

    def remove_files(self):
        selected_items = self.image_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "Warning", "No files selected for removal.")
            return

        for item in selected_items:
            index = self.image_list.row(item)
            file_path = self.selected_files.pop(index)
            if file_path in self.results:
                del self.results[file_path]
            self.image_list.takeItem(index)
        self.update_tabs()

    def update_tabs(self):
        self.tab_widget.clear()
        for file in self.selected_files:
            tab = QWidget()
            tab_layout = QHBoxLayout()

            # Image display
            image_display = QLabel()
            image_display.setAlignment(Qt.AlignCenter)
            image_display.setFixedSize(512, 512)

            # Results panel
            results_panel = QFrame()
            results_layout = QVBoxLayout()

            self.results_display = QLabel()
            self.results_display.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            self.results_display.setWordWrap(True)
            results_layout.addWidget(self.results_display)

            # Add spacer to push buttons to bottom
            results_layout.addItem(QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding))

            results_panel.setLayout(results_layout)

            if file in self.results:
                # Display processed image
                out_image = self.results[file]['outlined']
                height, width, ch = out_image.shape
                bytes_per_line = 3 * width
                qimg = QImage(out_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
                pix = QPixmap.fromImage(qimg).scaled(512, 512, Qt.KeepAspectRatio)
                image_display.setPixmap(pix)

                # Display results with updated terminology
                results_text = f"""
                <h3>{os.path.basename(file)}</h3>
                <p><b>Area:</b> {self.results[file]['area']} px²</p>
                <p><b>Confluence:</b> {self.results[file]['konf']}%</p>
                <p><b>Background:</b> {self.results[file]['kehr']}%</p>
                """
                self.results_display.setText(results_text)

            tab_layout.addWidget(image_display)
            tab_layout.addWidget(results_panel)
            tab.setLayout(tab_layout)

            self.tab_widget.addTab(tab, os.path.basename(file))

        # Add statistics tab if available
        if self.stats_df is not None:
            stats_tab = StatisticsTab(self.stats_df)
            self.tab_widget.addTab(stats_tab, "Statistics")

    def run_analysis(self):
        if not self.selected_files:
            QMessageBox.warning(self, "Warning", "No images selected.")
            return

        for path in self.selected_files:
            name = os.path.basename(path)
            mask, area, konf, kehr, orig = process_image(self.model, path)
            out_image, contours = draw_colony_outline(orig, mask)

            self.results[path] = {
                'outlined': out_image,
                'original': orig,
                'mask': mask,
                'contours': contours,
                'area': area,
                'konf': konf,
                'kehr': kehr  # Changed from 'kern' to 'kehr'
            }

        self.update_tabs()
        QMessageBox.information(self, "Analysis Complete", "All selected images have been processed.")

    def open_mask_editor(self):
        if not self.selected_files:
            QMessageBox.warning(self, "Error", "Please select an image first.")
            return

        current_index = self.tab_widget.currentIndex()
        if current_index == -1:
            return

        self.current_file = self.selected_files[current_index]
        if self.current_file not in self.results:
            QMessageBox.warning(self, "Error", "Please analyze the image first.")
            return

        original_img = self.results[self.current_file]['original']
        initial_mask = (self.results[self.current_file]['mask'].cpu().numpy() * 255).astype(np.uint8)

        editor = MaskEditor(original_img, initial_mask, self)
        if editor.exec() == QDialog.Accepted:
            self.update_mask(editor.get_result_mask())

    def update_mask(self, new_mask):
        if self.current_file:
            # Convert mask back to tensor
            mask_tensor = torch.from_numpy(new_mask / 255.0).float()

            # Recalculate metrics
            height, width = new_mask.shape[:2]
            area = (new_mask > 0).sum().item()
            total_pixels = width * height
            konf = round((area / total_pixels) * 100, 2)
            kehr = round(100 - konf, 2)  # Changed from kern to kehr

            # Update results
            orig_img = self.results[self.current_file]['original']
            out_image, contours = draw_colony_outline(orig_img, mask_tensor)

            self.results[self.current_file].update({
                'outlined': out_image,
                'mask': mask_tensor,
                'contours': contours,
                'area': area,
                'konf': konf,
                'kehr': kehr  # Changed from 'kern' to 'kehr'
            })

            self.update_tabs()

    def save_all_results(self):
        if not self.results:
            QMessageBox.warning(self, "Warning", "No results to save.")
            return

        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if not folder:
            return

        # Prepare results for Excel export
        excel_results = []

        for path, data in self.results.items():
            filename_base = os.path.splitext(os.path.basename(path))[0]

            # Save images and get metrics
            metrics = save_results(
                folder,
                filename_base,
                data['original'],
                data['outlined'],
                data['mask'],
                data['area'],
                data['konf'],
                data['kehr']  # Changed from 'kern' to 'kehr'
            )

            excel_results.append(metrics)

        # Save to Excel and get statistics
        excel_path, self.stats_df = save_results_to_excel(excel_results, folder)

        # Update tabs to include statistics
        self.update_tabs()

        QMessageBox.information(self, "Success", f"All results saved to {folder}\nExcel file: {excel_path}")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = []
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isfile(path):
                files.append(path)

        # Limit to 20 files
        if len(files) > 20:
            QMessageBox.warning(self, "Warning", "Maximum 20 images can be selected at once.")
            files = files[:20]

        self.add_files(files)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 248, 255))
    app.setPalette(palette)

    window = ConfluencerApp()
    window.show()
    sys.exit(app.exec())