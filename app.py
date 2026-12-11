import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QFont, QImage, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from class_info import DISCLAIMER, display_name, risk_label
from image_files import open_rgb
from inference import analyze, load_checkpoint
from pipeline import device_for

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / 'weights' / 'best.pt'
APP_NAME = 'Cilt Lezyonu Analizi'

MODEL_CHECKPOINTS = {
    'densenet121': ('DenseNet 121', ROOT / 'weights' / 'densenet121.pt'),
    'densenet169': ('DenseNet 169', ROOT / 'weights' / 'densenet169.pt'),
    'densenet201': ('DenseNet 201', ROOT / 'weights' / 'densenet201.pt'),
}


def label(text='', role=''):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(role)
    return widget


def button(text, role=''):
    widget = QPushButton(text)
    widget.setObjectName(role)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.setMinimumHeight(38)
    return widget


def card():
    widget = QFrame()
    widget.setObjectName('card')
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(18, 18, 18, 18)
    layout.setSpacing(11)
    return widget, layout


class ImageView(QLabel):
    def __init__(self, placeholder):
        super().__init__()
        self.placeholder = placeholder
        self.source = None
        self.setObjectName('imageView')
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.show_image(None)

    def show_image(self, image):
        self.source = None
        if image is not None:
            rgb = image.convert('RGB')
            width, height = rgb.size
            pixels = QImage(rgb.tobytes(), width, height, 3 * width, QImage.Format.Format_RGB888)
            self.source = QPixmap.fromImage(pixels.copy())
        self.refresh()

    def refresh(self):
        if self.source is None:
            self.setText(self.placeholder)
        else:
            self.setPixmap(self.source.scaled(self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()


class Task(QThread):
    def __init__(self, action, parent):
        super().__init__(parent)
        self.action = action
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.action()
        except Exception as error:
            self.error = str(error) or type(error).__name__


def save_result(path, model_name, image_name, classes, scores, target, image, heat, overlay):
    fig = Figure(figsize=(11.4, 6.3), facecolor='#f3f6fa', layout='constrained')
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 3, height_ratios=[2.2, 1])
    best = int(np.argmax(scores))
    title = f'{APP_NAME}  |  {model_name}\n{image_name}  ·  Tahmin: {display_name(classes[best])} (%{scores[best] * 100:.1f})'
    fig.suptitle(title, color='#12263c', fontsize=13, fontweight='bold')
    views = [('Orijinal', image), ('Grad-CAM', heat), ('Bindirme', overlay)] if heat is not None else [('Orijinal', image)]
    for i, (caption, picture) in enumerate(views):
        ax = fig.add_subplot(grid[0, i] if len(views) == 3 else grid[0, :])
        ax.imshow(picture)
        if target is not None and i == 1:
            caption = f'{caption}  |  Hedef: {classes[target]}'
        ax.set_title(caption, color='#12263c')
        ax.set_axis_off()
    ax = fig.add_subplot(grid[1, :], facecolor='#f3f6fa')
    classes = [display_name(c) for c in classes]
    colors = ['#087c78' if i == best else '#9cb4cd' for i in range(len(classes))]
    bars = ax.barh(classes, scores, color=colors)
    ax.bar_label(bars, labels=[f'%{score * 100:.1f}' for score in scores], padding=4, color='#12263c')
    ax.set(xlim=(0, 1.12), xticks=[], title='Sınıf skorları (softmax)')
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(path, format='png', dpi=190)


class MainWindow(QMainWindow):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.model = self.image = self.scores = None
        self.heat = self.overlay = self.cam_target = None
        self.classes = []
        self.task = None
        self.on_result = None
        self.checkpoint_path = self.image_path = None
        self.setWindowTitle(APP_NAME)
        self.resize(1220, 790)
        self.setMinimumSize(1050, 660)
        self.build_ui()
        self.sync_controls()

    def build_ui(self):
        central = QWidget()
        central.setObjectName('workspace')
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(14)
        header = QHBoxLayout()
        title = QVBoxLayout()
        title.setSpacing(3)
        title.addWidget(label(APP_NAME, 'title'))
        title.addWidget(label('Dermatoskopi sınıflandırma ve Grad-CAM', 'muted'))
        header.addLayout(title, 1)
        header.addWidget(label(str(self.device).upper(), 'device'), alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)
        sidebar = QVBoxLayout()
        sidebar.setSpacing(14)

        model_card, model_layout = card()
        model_card.setFixedWidth(282)
        model_layout.addWidget(label('1 · Model', 'section'))
        self.model_buttons = {}
        for key, (display, _) in MODEL_CHECKPOINTS.items():
            model_button = button(display)
            model_button.clicked.connect(lambda _, k=key: self.select_model(k))
            self.model_buttons[key] = model_button
            model_layout.addWidget(model_button)
        self.checkpoint_text = label('Analiz için bir model seçin', 'muted')
        self.checkpoint_text.setWordWrap(True)
        model_layout.addWidget(self.checkpoint_text)
        sidebar.addWidget(model_card)

        image_card, image_layout = card()
        image_card.setFixedWidth(282)
        image_layout.addWidget(label('2 · Görüntü', 'section'))
        self.image_button = button('Görüntü yükle')
        self.image_button.clicked.connect(self.choose_image)
        image_layout.addWidget(self.image_button)
        self.image_text = label('Görüntü seçilmedi', 'muted')
        self.image_text.setWordWrap(True)
        image_layout.addWidget(self.image_text)
        sidebar.addWidget(image_card)

        action_card, action_layout = card()
        action_card.setFixedWidth(282)
        action_layout.addWidget(label('3 · Analiz', 'section'))
        self.predict_button = button('Tahmin yap', 'primary')
        self.predict_button.clicked.connect(lambda: self.run_analysis(False))
        action_layout.addWidget(self.predict_button)
        self.cam_button = button('Grad-CAM oluştur')
        self.cam_button.clicked.connect(lambda: self.run_analysis(True))
        action_layout.addWidget(self.cam_button)
        target_row = QHBoxLayout()
        target_row.addWidget(label('Hedef', 'muted'))
        self.target = QComboBox()
        self.target.addItem('Tahmin edilen sınıf', None)
        self.target.currentIndexChanged.connect(self.clear_cam)
        self.target.setMinimumWidth(160)
        target_row.addWidget(self.target, 1)
        action_layout.addLayout(target_row)
        self.export_button = button('PNG raporu kaydet')
        self.export_button.clicked.connect(self.export_result)
        action_layout.addWidget(self.export_button)
        sidebar.addWidget(action_card)

        score_card, scores_layout = card()
        score_card.setFixedWidth(282)
        scores_layout.addWidget(label('Tahmin', 'section'))
        self.top_prediction = label('Henüz tahmin yapılmadı', 'result')
        self.top_prediction.setWordWrap(True)
        scores_layout.addWidget(self.top_prediction)
        scores_layout.addWidget(label('Sınıf skorları (softmax)', 'muted'))
        self.score_rows = QVBoxLayout()
        self.score_rows.setSpacing(7)
        scores_layout.addLayout(self.score_rows)
        scores_layout.addStretch(1)
        sidebar.addWidget(score_card, 1)

        sidebar_area = QWidget()
        sidebar_area.setLayout(sidebar)
        sidebar_area.setObjectName('sidebarArea')
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidget(sidebar_area)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body.addWidget(sidebar_scroll)

        viewer, viewer_layout = card()
        tabs = QHBoxLayout()
        tabs.setSpacing(8)
        self.view_mode = 'original'
        self.view_tabs = {}
        for key, caption in [('original', 'Orijinal'), ('heat', 'Isı haritası'), ('overlay', 'Bindirme')]:
            tab = button(caption, 'tab')
            tab.setCheckable(True)
            tab.clicked.connect(lambda _, k=key: self.select_view(k))
            self.view_tabs[key] = tab
            tabs.addWidget(tab)
        tabs.addStretch(1)
        viewer_layout.addLayout(tabs)
        self.stage = ImageView('Bir cilt lezyonu görüntüsü yükleyin')
        viewer_layout.addWidget(self.stage, 1)
        body.addWidget(viewer, 1)
        layout.addLayout(body, 1)

        bottom = QHBoxLayout()
        self.status = label('Başlamak için bir model ve görüntü seçin.', 'status')
        bottom.addWidget(self.status, 1)
        bottom.addWidget(label(DISCLAIMER, 'muted'))
        layout.addLayout(bottom)
        QShortcut('Ctrl+O', self, activated=self.choose_image)

    def sync_controls(self):
        idle = self.task is None
        ready = idle and self.model is not None and self.image is not None
        for model_button in self.model_buttons.values():
            model_button.setEnabled(idle)
        self.image_button.setEnabled(idle)
        self.predict_button.setEnabled(ready)
        self.cam_button.setEnabled(ready)
        self.target.setEnabled(ready)
        self.export_button.setEnabled(idle and self.scores is not None)

    def begin(self, action, callback, message):
        if self.task is not None:
            return
        self.on_result = callback
        self.task = Task(action, self)
        self.task.finished.connect(self.complete)
        self.status.setText(message)
        self.sync_controls()
        self.task.start()

    def complete(self):
        task = self.task
        callback = self.on_result
        self.task = self.on_result = None
        try:
            if task.error is not None:
                raise ValueError(task.error)
            callback(task.result)
        except Exception as error:
            self.status.setText('İşlem tamamlanamadı.')
            QMessageBox.warning(self, APP_NAME, str(error))
        finally:
            task.deleteLater()
            self.sync_controls()

    def select_model(self, key):
        if self.task is not None:
            return
        display, path = MODEL_CHECKPOINTS[key]
        if not path.is_file():
            QMessageBox.warning(self, APP_NAME, f'Ağırlık dosyası bulunamadı:\n{path}')
            return
        self.begin(lambda: load_checkpoint(path, self.device),
                   lambda payload: self.accept_checkpoint(path, payload), f'{display} yükleniyor…')

    def open_checkpoint(self, path):
        self.begin(lambda: load_checkpoint(path, self.device),
                   lambda payload: self.accept_checkpoint(path, payload), 'Model ağırlığı yükleniyor…')

    def accept_checkpoint(self, path, payload):
        self.model, self.model_name, self.classes, self.preprocess, self.transform = payload
        self.checkpoint_path = path
        size = self.preprocess['image_size']
        display = MODEL_CHECKPOINTS.get(self.model_name, (self.model_name, None))[0]
        self.checkpoint_text.setText(f'{display}  ·  {size} × {size}\n{path.name}')
        self.checkpoint_text.setToolTip(str(path))
        for key, model_button in self.model_buttons.items():
            active = key == self.model_name
            model_button.setObjectName('primary' if active else '')
            model_button.style().unpolish(model_button)
            model_button.style().polish(model_button)
        self.target.clear()
        self.target.addItem('Tahmin edilen sınıf', None)
        for i, name in enumerate(self.classes):
            self.target.addItem(name, i)
        self.clear_results()
        self.status.setText('Model yüklendi. Görüntü yükleyebilir veya analizi başlatabilirsiniz.')

    def choose_image(self):
        if self.task is not None:
            return
        start = self.image_path.parent if self.image_path else ROOT
        name, _ = QFileDialog.getOpenFileName(self, 'Cilt lezyonu görüntüsü seçin', str(start),
                                              'Görüntü (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)')
        if name:
            self.open_image(Path(name))

    def open_image(self, path):
        self.begin(lambda: open_rgb(path), lambda image: self.accept_image(path, image), 'Görüntü açılıyor…')

    def accept_image(self, path, image):
        self.image_path, self.image = path, image
        self.image_text.setText(f'{path.name}\n{image.width} × {image.height} px')
        self.image_text.setToolTip(str(path))
        self.view_mode = 'original'
        self.clear_results()
        self.status.setText('Görüntü yüklendi.')

    def clear_cam(self, *_):
        self.heat = self.overlay = self.cam_target = None
        if self.view_mode in ('heat', 'overlay'):
            self.view_mode = 'original'
        self.sync_view()

    def select_view(self, key):
        if key == 'heat' and self.heat is None:
            return
        if key == 'overlay' and self.overlay is None:
            return
        self.view_mode = key
        self.sync_view()

    def sync_view(self):
        for key, tab in self.view_tabs.items():
            tab.setChecked(key == self.view_mode)
            tab.setEnabled(key == 'original' or (key == 'heat' and self.heat is not None)
                           or (key == 'overlay' and self.overlay is not None))
        if self.view_mode == 'heat' and self.heat is not None:
            self.stage.show_image(self.heat)
        elif self.view_mode == 'overlay' and self.overlay is not None:
            self.stage.show_image(self.overlay)
        else:
            self.stage.show_image(self.image)

    def clear_results(self):
        self.clear_cam()
        self.scores = None
        self.top_prediction.setText('Henüz tahmin yapılmadı')
        self.replace_scores()

    def replace_scores(self):
        while self.score_rows.count():
            self.score_rows.takeAt(0).widget().deleteLater()
        if self.scores is None:
            return
        for name, score in zip(self.classes, self.scores):
            row = QWidget()
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(3)
            captions = QHBoxLayout()
            captions.addWidget(label(display_name(name), 'caption'), 1)
            captions.addWidget(label(f'%{score * 100:.1f}', 'muted'))
            row_layout.addLayout(captions)
            progress = QProgressBar()
            progress.setRange(0, 1000)
            progress.setValue(round(score * 1000))
            progress.setTextVisible(False)
            row_layout.addWidget(progress)
            self.score_rows.addWidget(row)

    def run_analysis(self, with_cam):
        if self.model is None or self.image is None:
            return
        target = self.target.currentData()
        self.begin(lambda: analyze(self.model, self.transform, self.device, self.image, self.preprocess,
                                   with_cam=with_cam, target=target), self.accept_analysis,
                   'Grad-CAM hesaplanıyor…' if with_cam else 'Tahmin hesaplanıyor…')

    def accept_analysis(self, output):
        self.scores, self.cam_target, self.heat, self.overlay = output
        best = int(np.argmax(self.scores))
        self.top_prediction.setText(f'{display_name(self.classes[best])}\n%{100 * self.scores[best]:.1f} · {risk_label(self.classes[best])}')
        self.replace_scores()
        self.view_mode = 'overlay' if self.heat is not None else 'original'
        self.sync_view()
        self.status.setText(f'Grad-CAM hedefi: {self.classes[self.cam_target]}' if self.heat is not None else 'Tahmin hazır.')

    def export_result(self):
        default = self.image_path.with_name(f'{self.image_path.stem}_CiltAnaliz.png')
        name, _ = QFileDialog.getSaveFileName(self, 'Görsel raporu kaydedin', str(default), 'PNG (*.png)')
        if name:
            path = Path(name)
            if path.suffix.lower() != '.png':
                path = path.with_suffix('.png')
            self.begin(lambda: save_result(path, self.model_name, self.image_path.name, self.classes, self.scores,
                                           self.cam_target, self.image, self.heat, self.overlay),
                       lambda _: self.status.setText(f'Görsel rapor kaydedildi: {path.name}'), 'Görsel rapor kaydediliyor…')

    def closeEvent(self, event):
        if self.task is not None:
            self.status.setText('Pencereyi kapatmadan önce işlemin bitmesini bekleyin.')
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description='Cilt lezyonu masaüstü analizi.')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setStyle('Fusion')
    app.setFont(QFont('Segoe UI', 10))
    app.setStyleSheet((ROOT / 'app.qss').read_text(encoding='utf-8'))
    try:
        device = device_for(args.device)
    except (ValueError, RuntimeError) as error:
        QMessageBox.critical(None, APP_NAME, str(error))
        return 1
    window = MainWindow(device)
    window.show()
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
    if args.checkpoint or checkpoint.is_file():
        QTimer.singleShot(0, lambda: window.open_checkpoint(checkpoint))
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
