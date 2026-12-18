"""
report_log.py
=============
터미널에 출력하면서 같은 내용을 reports/ 아래 로그 파일에도 저장하는 작은 도우미입니다.
"""

import os

REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


class ReportLog:
    def __init__(self, filename):
        self.path = os.path.join(REPORT_DIR, filename)
        self.lines = []

    def __call__(self, msg=""):
        print(msg)
        self.lines.append(str(msg))

    def save(self):
        os.makedirs(REPORT_DIR, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")
        print(f"\n[저장] {os.path.relpath(self.path)}")
