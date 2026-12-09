"""화면 앱의 '학습' 탭: 녹음 폴더를 골라 GPT-SoVITS 학습을 돌리고 모델 폴더로 내보낸다.

학습 도구의 명령을 그대로 차례로 실행한다 (CLI와 같은 코드를 씀):
  1. tts-train/prepare_data.py --voice <이름> --engine gptsovits      (데이터 정리)
  2. tts-train/train_gptsovits.py --voice <이름> --export-name <모델>  (학습 + 내보내기)

GPT-SoVITS가 설치된 Python(.venv-gptsovits)으로 gui.py를 실행해야 학습이 된다.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from PySide6.QtCore import QProcess, QProcessEnvironment, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

SPEAK_DIR = Path(__file__).resolve().parent
PROJECT = SPEAK_DIR.parent
TRAIN_DIR = PROJECT / "tts-train"
DATA_DIR = TRAIN_DIR / "data"
MODELS = SPEAK_DIR / "models"
TO_DELETE = PROJECT / "_to_delete"  # 지우지 않고 옮겨 두는 곳 (CLAUDE.md 약속)


def gptsovits_repo() -> Path:
    cfg = tomllib.loads((TRAIN_DIR / "config.toml").read_text(encoding="utf-8-sig"))
    engines_dir = Path(cfg["engines"]["dir"])
    if not engines_dir.is_absolute():
        engines_dir = TRAIN_DIR / engines_dir
    return engines_dir / cfg["engines"]["gptsovits"]["folder"]


def voice_names() -> list[str]:
    """data/ 아래에서 metadata.csv가 있는 폴더 이름들."""
    if not DATA_DIR.is_dir():
        return []
    return sorted(p.name for p in DATA_DIR.iterdir() if (p / "metadata.csv").is_file())


class TrainTab(QWidget):
    trained = Signal(str)        # 내보낸 모델 이름 (읽기 탭이 목록을 새로 읽게)
    running_changed = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.proc: QProcess | None = None
        self.queue: list[tuple[str, list[str]]] = []
        self.started = 0.0
        self.step_started = 0.0
        self.export_edited = False

        # 설정
        self.voice_box = QComboBox()
        self.refresh_btn = QPushButton("새로고침")
        voice_row = QHBoxLayout()
        voice_row.addWidget(self.voice_box, 1)
        voice_row.addWidget(self.refresh_btn)
        self.export_name = QLineEdit()
        self.version = QComboBox()
        self.version.addItems(["v2", "v2Pro", "v2ProPlus"])
        self.sovits_epochs = self._spin(1, 100, 8)
        self.gpt_epochs = self._spin(1, 100, 15)
        self.batch = self._spin(1, 32, 4)
        self.prepare = QCheckBox("데이터 정리부터 (녹음이나 metadata.csv를 바꿨으면 켠다)")
        self.prepare.setChecked(True)

        form = QFormLayout()
        form.addRow("녹음 폴더 (tts-train/data/)", voice_row)
        form.addRow("내보낼 모델 이름", self.export_name)
        form.addRow("기본 모델 버전", self.version)
        form.addRow("SoVITS 학습 횟수", self.sovits_epochs)
        form.addRow("GPT 학습 횟수", self.gpt_epochs)
        form.addRow("batch (GPU 메모리 작으면 줄임)", self.batch)
        form.addRow("", self.prepare)

        self.start_btn = QPushButton("학습 시작")
        self.stop_btn = QPushButton("멈춤")
        self.state = QLabel("녹음 폴더를 고르고 학습 시작을 누르세요")
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addStretch(1)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.state)
        layout.addWidget(QLabel("학습 기록"))
        layout.addWidget(self.log, 1)

        self.refresh_btn.clicked.connect(self.refresh_voices)
        self.voice_box.currentTextChanged.connect(self.on_voice_changed)
        self.export_name.textEdited.connect(lambda _: setattr(self, "export_edited", True))
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)

        self.refresh_voices()
        self.set_running(False)

    @staticmethod
    def _spin(lo: int, hi: int, value: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(lo, hi)
        box.setValue(value)
        return box

    # ---- 설정 ----

    def refresh_voices(self) -> None:
        current = self.voice_box.currentText()
        self.voice_box.clear()
        self.voice_box.addItems(voice_names())
        if current:
            self.voice_box.setCurrentText(current)
        if self.voice_box.count() == 0:
            self.state.setText(f"녹음 폴더가 없습니다: {DATA_DIR}/<이름>/metadata.csv + wavs/")

    @Slot(str)
    def on_voice_changed(self, voice: str) -> None:
        if not self.export_edited:
            self.export_name.setText(f"{voice}_trained" if voice else "")

    def set_running(self, running: bool) -> None:
        for w in (self.voice_box, self.refresh_btn, self.export_name, self.version,
                  self.sovits_epochs, self.gpt_epochs, self.batch, self.prepare, self.start_btn):
            w.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.running_changed.emit(running)

    def is_running(self) -> bool:
        return self.proc is not None

    # ---- 시작 전 확인 ----

    def check_before_start(self, voice: str, export: str) -> bool:
        if not voice:
            QMessageBox.warning(self, "학습", "녹음 폴더를 고르세요")
            return False
        if not export or any(c in export for c in '\\/:*?"<>|'):
            QMessageBox.warning(self, "학습", "모델 이름에 쓸 수 없는 글자가 있습니다")
            return False
        if (MODELS / export / "model.json").exists():
            # 학습 도구는 있는 모델을 덮어쓰지 않는다. 끝까지 학습하고 나서 실패하지 않게 미리 막는다
            QMessageBox.warning(self, "학습", f"이미 있는 모델 이름입니다: {export}\n다른 이름을 주세요")
            return False
        if not (gptsovits_repo() / "GPT_SoVITS").is_dir():
            QMessageBox.warning(self, "학습", "GPT-SoVITS가 없습니다. tts-train/setup_engines.py를 먼저 실행하세요")
            return False

        # 같은 이름으로 다시 학습하면 GPT-SoVITS가 이전 중간 기록에서 이어서 하려다 건너뛰거나 실패한다
        logs = gptsovits_repo() / "logs" / voice
        old = [p for p in logs.glob("logs_s[12]_*") if p.is_dir()]
        if old:
            answer = QMessageBox.question(
                self, "이전 학습 기록",
                f"{voice}의 이전 학습 기록이 있습니다:\n" + "\n".join(p.name for p in old)
                + f"\n\n처음부터 다시 학습하려면 이 기록을 {TO_DELETE.name}/로 옮겨야 합니다. 옮길까요?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
            dst = TO_DELETE / f"{voice}_logs_{time.strftime('%Y%m%d-%H%M%S')}"
            dst.mkdir(parents=True, exist_ok=True)
            for p in old:
                shutil.move(str(p), str(dst / p.name))
            self.log.appendPlainText(f"이전 학습 기록을 옮김: {dst}")
        return True

    # ---- 실행 ----

    def start(self) -> None:
        voice = self.voice_box.currentText()
        export = self.export_name.text().strip()
        if not self.check_before_start(voice, export):
            return

        py = sys.executable  # .venv-gptsovits의 Python (GPT-SoVITS 패키지가 있는 곳)
        self.queue = []
        if self.prepare.isChecked():
            self.queue.append(("데이터 정리", [str(TRAIN_DIR / "prepare_data.py"), "--voice", voice, "--engine", "gptsovits"]))
        self.queue.append(("학습 + 내보내기", [
            str(TRAIN_DIR / "train_gptsovits.py"), "--voice", voice, "--export-name", export,
            "--version", self.version.currentText(),
            "--sovits-epochs", str(self.sovits_epochs.value()),
            "--gpt-epochs", str(self.gpt_epochs.value()),
            "--batch", str(self.batch.value()),
            "--python", py,
        ]))
        self.export = export
        self.log.clear()
        self.log.appendPlainText(f"목소리 {voice} → 모델 {export}")
        self.started = time.perf_counter()
        self.set_running(True)
        self.run_next()

    def run_next(self) -> None:
        if not self.queue:
            took = time.perf_counter() - self.started
            self.state.setText(f"완료: {self.export} ({took / 60:.1f}분). 읽기 탭에서 불러올 수 있습니다")
            self.log.appendPlainText(f"\n== 완료 ({took / 60:.1f}분) ==")
            self.proc = None
            self.set_running(False)
            self.trained.emit(self.export)
            return

        title, args = self.queue.pop(0)
        self.state.setText(f"{title} 중...")
        self.log.appendPlainText(f"\n== {title} ==")
        self.step_started = time.perf_counter()

        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")  # 윈도우 콘솔 코드페이지(cp949)와 상관없이 한글 출력
        env.insert("PYTHONUNBUFFERED", "1")      # 출력을 바로바로 받는다
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(TRAIN_DIR))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self.on_output)
        proc.finished.connect(self.on_step_finished)
        proc.errorOccurred.connect(self.on_error)
        self.proc = proc
        proc.start(sys.executable, args)

    @Slot()
    def on_output(self) -> None:
        if self.proc is None:
            return
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in text.replace("\r\n", "\n").split("\n"):
            line = line.rsplit("\r", 1)[-1].rstrip()  # 진행 막대(\r로 덮어씀)는 마지막 상태만
            if line:
                self.log.appendPlainText(line)

    @Slot(int, QProcess.ExitStatus)
    def on_step_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        if self.proc is None:  # 멈춤으로 끝남
            return
        took = time.perf_counter() - self.step_started
        if status != QProcess.ExitStatus.NormalExit or code != 0:
            self.fail(f"실패 (종료 코드 {code}, {took:.0f}초). 위 기록을 확인하세요")
            return
        self.log.appendPlainText(f"-- {took:.0f}초 걸림")
        self.run_next()

    @Slot(QProcess.ProcessError)
    def on_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.fail(f"실행하지 못했습니다: {sys.executable}")

    def fail(self, msg: str) -> None:
        self.state.setText(msg)
        self.log.appendPlainText(f"[오류] {msg}")
        self.proc = None
        self.queue = []
        self.set_running(False)

    def stop(self) -> None:
        """학습 스크립트와 그 아래에서 도는 GPT-SoVITS 프로세스까지 모두 끝낸다."""
        proc, self.proc = self.proc, None
        self.queue = []
        if proc is not None and proc.state() != QProcess.ProcessState.NotRunning:
            kill_tree(int(proc.processId()))
            proc.kill()
            proc.waitForFinished(3000)
        self.state.setText("멈춤")
        self.log.appendPlainText("\n■ 멈춤 (중간 기록은 GPT-SoVITS logs/에 남음)")
        self.set_running(False)


def kill_tree(pid: int) -> None:
    """자식 프로세스까지 끝낸다. 부모만 끝내면 s2_train.py 같은 학습 프로세스가 GPU를 쥔 채 남는다."""
    try:
        import psutil  # GPT-SoVITS 요구 목록에 있음
    except ImportError:
        if os.name == "nt":
            os.system(f"taskkill /PID {pid} /T /F >NUL 2>&1")
        return
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    for child in parent.children(recursive=True):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
