"""컴퓨터 내장 목소리 엔진. 설치 없이 실행 앱의 흐름을 시험하는 용도.

- 맥: say (model.json의 voice, 기본 Yuna)
- 윈도우: PowerShell + System.Speech (설치된 한국어 목소리가 있으면 그것)
글은 명령줄이 아니라 표준 입력으로 넘긴다 (따옴표·특수문자 문제 방지).
"""

from __future__ import annotations

import platform
import shutil
import subprocess

from .base import Audio, Engine

WIN_SCRIPT = r"""
[Console]::InputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$ko = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'ko*' } | Select-Object -First 1
if ($ko) { $s.SelectVoice($ko.VoiceInfo.Name) }
$s.Rate = [int]$env:TTS_RATE
$s.Speak([Console]::In.ReadToEnd())
"""


class SystemEngine(Engine):
    def __init__(self, model_dir, spec) -> None:
        super().__init__(model_dir, spec)
        self.os = platform.system()
        self.proc: subprocess.Popen | None = None
        if self.os == "Darwin":
            if not shutil.which("say"):
                raise RuntimeError("say 명령이 없습니다")
        elif self.os == "Windows":
            self.ps = shutil.which("powershell") or shutil.which("pwsh")
            if not self.ps:
                raise RuntimeError("PowerShell이 없습니다")
        else:
            raise RuntimeError(f"{self.os}의 내장 목소리는 지원하지 않습니다")

    def _command(self) -> tuple[list[str], dict | None]:
        if self.os == "Darwin":
            cmd = ["say", "-f", "-"]
            if voice := self.spec.get("voice"):
                cmd += ["-v", voice]
            if rate := self.spec.get("rate"):
                cmd += ["-r", str(rate)]  # 분당 단어 수
            return cmd, None
        import os

        env = dict(os.environ, TTS_RATE=str(self.spec.get("win_rate", 0)))  # -10 ~ 10
        return [self.ps, "-NoProfile", "-Command", WIN_SCRIPT], env

    def speak(self, text: str, lang: str | None = None) -> Audio | None:
        cmd, env = self._command()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env)
        try:
            self.proc.communicate(text.encode("utf-8"))
        finally:
            self.proc = None
        return None

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
