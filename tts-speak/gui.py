"""화면 앱: 글을 입력하면 고른 목소리로 읽는다 (PySide6, 맥·윈도우 공통).

사용:
  python gui.py                   # 모델은 화면에서 고름
  python gui.py nishow_trained    # 이 모델을 바로 불러옴

모델의 엔진에 맞는 가상환경에서 실행한다 (GPT-SoVITS는 .venv-gptsovits, MeloTTS는 .venv-melo).
다른 엔진의 모델을 고르면 불러오기 오류가 화면에 나온다.

조작:
  Ctrl+Enter (맥 ⌘+Enter)  읽기
  Esc                       멈춤
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot  # noqa: E402
from PySide6.QtGui import QKeySequence, QShortcut  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import audio as audio_io  # noqa: E402
from engines import Engine, load_engine  # noqa: E402
from speak import MODELS, model_names  # noqa: E402

OUT_DIR = ROOT / "out" / "gui"


class Worker(QObject):
    """무거운 일(모델 불러오기, 소리 만들기, 재생)을 화면과 다른 스레드에서 한다."""

    loaded = Signal(str, float)          # 모델 이름, 걸린 초
    load_failed = Signal(str)            # 오류 문구
    status = Signal(str)                 # 진행 상태
    spoken = Signal(str)                 # 한 번 읽기 결과 한 줄
    failed = Signal(str)
    finished = Signal()                  # 읽기 끝 (성공·실패·멈춤 모두)

    def __init__(self) -> None:
        super().__init__()
        self.engine: Engine | None = None
        self.count = 0
        self.stopped = False

    @Slot(str)
    def load(self, name: str) -> None:
        self.engine = None  # 이전 모델을 놓는다 (메모리)
        started = time.perf_counter()
        try:
            self.engine = load_engine(MODELS / name)
        except Exception as e:  # noqa: BLE001 - 이유를 화면에 그대로 보여 준다
            self.load_failed.emit(f"{type(e).__name__}: {e}")
            return
        self.loaded.emit(name, time.perf_counter() - started)

    @Slot(str, float, bool)
    def speak(self, text: str, speed: float, save: bool) -> None:
        self.stopped = False
        try:
            if self.engine is None:
                raise RuntimeError("먼저 모델을 불러오세요")
            self.engine.spec["speed"] = speed  # 엔진은 읽을 때마다 spec의 speed를 본다
            self.status.emit("소리 만드는 중...")
            started = time.perf_counter()
            audio = self.engine.speak(text)
            took = time.perf_counter() - started
            if self.stopped:
                self.spoken.emit("■ 멈춤")
                return
            if audio is None:  # 엔진이 직접 읽음 (컴퓨터 내장 목소리)
                self.spoken.emit(f"✓ {took:.2f}초 | {text[:40]}")
                return
            self.count += 1
            line = f"▶ 생성 {took:.2f}초, 소리 {audio.seconds:.1f}초, RTF {took / max(audio.seconds, 1e-6):.2f} | {text[:40]}"
            if save:
                line += f"\n   저장: {audio_io.save_wav(audio, OUT_DIR, self.count)}"
            self.spoken.emit(line)
            self.status.emit("재생 중...")
            audio_io.play(audio)
        except Exception as e:  # noqa: BLE001 - 한 번 실패해도 앱은 계속
            self.failed.emit(f"{type(e).__name__}: {e}")
        finally:
            self.finished.emit()

    def stop(self) -> None:
        """화면 스레드에서 직접 부른다 (작업 스레드는 읽느라 바쁠 수 있음)."""
        self.stopped = True
        if self.engine is not None:
            self.engine.stop()
        audio_io.stop()


class Window(QMainWindow):
    request_load = Signal(str)
    request_speak = Signal(str, float, bool)

    def __init__(self, initial: str | None) -> None:
        super().__init__()
        self.setWindowTitle("tts-speak")
        self.resize(640, 480)

        # 위: 모델 고르기
        self.model_box = QComboBox()
        for name, engine in model_names():
            self.model_box.addItem(f"{name}  ({engine})", name)
        self.load_btn = QPushButton("불러오기")
        self.state = QLabel("모델을 고르고 불러오세요")
        top = QHBoxLayout()
        top.addWidget(QLabel("모델"))
        top.addWidget(self.model_box, 1)
        top.addWidget(self.load_btn)

        # 가운데: 글 입력
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("읽을 글을 입력하세요. Ctrl+Enter(맥 ⌘+Enter)로 읽기")

        # 아래: 읽기 / 멈춤 / 속도 / 저장
        self.speak_btn = QPushButton("읽기")
        self.stop_btn = QPushButton("멈춤")
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.5, 2.0)
        self.speed.setSingleStep(0.1)
        self.speed.setValue(1.0)
        self.speed.setSuffix(" 배")
        self.save = QCheckBox("wav로 저장")
        buttons = QHBoxLayout()
        buttons.addWidget(self.speak_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addStretch(1)
        buttons.addWidget(QLabel("속도"))
        buttons.addWidget(self.speed)
        buttons.addWidget(self.save)

        # 맨 아래: 기록
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(self.state)
        layout.addWidget(self.text, 2)
        layout.addLayout(buttons)
        layout.addWidget(QLabel("기록"))
        layout.addWidget(self.log, 1)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        # 작업 스레드
        self.thread = QThread(self)
        # 맥의 QThread 기본 스택(512KB)으로는 PyTorch 모델을 불러오다 SIGBUS로 죽는다
        self.thread.setStackSize(64 * 1024 * 1024)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.request_load.connect(self.worker.load)
        self.request_speak.connect(self.worker.speak)
        self.worker.loaded.connect(self.on_loaded)
        self.worker.load_failed.connect(self.on_load_failed)
        self.worker.status.connect(self.state.setText)
        self.worker.spoken.connect(self.log.appendPlainText)
        self.worker.failed.connect(lambda msg: self.log.appendPlainText(f"[오류] {msg}"))
        self.worker.finished.connect(self.on_finished)
        self.thread.start()

        self.load_btn.clicked.connect(self.load_model)
        self.speak_btn.clicked.connect(self.speak)
        self.stop_btn.clicked.connect(self.worker.stop)
        QShortcut(QKeySequence("Ctrl+Return"), self, self.speak)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.worker.stop)

        self.set_busy(False, ready=False)
        if initial:
            index = self.model_box.findData(initial)
            if index < 0:
                self.log.appendPlainText(f"[오류] 모델이 없습니다: {initial}")
            else:
                self.model_box.setCurrentIndex(index)
                self.load_model()

    def set_busy(self, busy: bool, ready: bool = True) -> None:
        self.model_box.setEnabled(not busy)
        self.load_btn.setEnabled(not busy)
        self.speak_btn.setEnabled(not busy and ready)

    def load_model(self) -> None:
        name = self.model_box.currentData()
        self.set_busy(True)
        self.state.setText(f"{name} 불러오는 중... (처음엔 오래 걸릴 수 있음)")
        self.request_load.emit(name)

    @Slot(str, float)
    def on_loaded(self, name: str, took: float) -> None:
        self.state.setText(f"준비 완료: {name} ({took:.1f}초)")
        self.log.appendPlainText(f"모델 불러옴: {name} ({took:.1f}초)")
        self.set_busy(False)
        self.text.setFocus()

    @Slot(str)
    def on_load_failed(self, msg: str) -> None:
        self.state.setText("불러오기 실패")
        self.log.appendPlainText(f"[불러오기 실패] {msg}")
        self.set_busy(False, ready=False)

    def speak(self) -> None:
        text = self.text.toPlainText().strip()
        if not text or not self.speak_btn.isEnabled():
            return
        self.set_busy(True)
        self.request_speak.emit(text, self.speed.value(), self.save.isChecked())

    @Slot()
    def on_finished(self) -> None:
        self.state.setText(f"준비 완료: {self.model_box.currentData()}")
        self.set_busy(False)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 이름
        self.worker.stop()
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = Window(sys.argv[1] if len(sys.argv) > 1 else None)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
