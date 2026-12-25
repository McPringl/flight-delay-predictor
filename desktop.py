"""
The Windows app: shows the chat page in its own window, no browser or Python needed.

build_exe.bat turns this file into FlightDelayChat.exe. To try it without building:
    python desktop.py        (needs the packages in requirements-desktop.txt)

It runs as two processes. The first shows the window. It starts a second copy of
itself with "--server", which runs the Streamlit page on this computer only.
"""

import ctypes
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
LOG_FILE = Path(tempfile.gettempdir()) / "FlightDelayChat.log"
START_TIMEOUT = 120          # seconds; the first start can be slow while antivirus scans the files

STARTING_PAGE = """<body style="font-family:Segoe UI,sans-serif;display:grid;place-items:center;height:90vh">
<h2>✈️ Starting Flight delay chat…</h2></body>"""
FAILED_PAGE = f"""<body style="font-family:Segoe UI,sans-serif;padding:3em">
<h2>Flight delay chat could not start</h2><p>Details are in:<br><code>{LOG_FILE}</code></p></body>"""


# ----------------------------------------------------------------------------
# The server process
# ----------------------------------------------------------------------------
def exit_with_parent(parent_pid: int) -> None:
    """Stop the server when the window process ends, even if it crashed."""
    synchronize = 0x00100000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    handle = kernel32.OpenProcess(synchronize, False, parent_pid)
    if handle:
        kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
    os._exit(0)


def run_server(port: int, parent_pid: int) -> None:
    # A windowed .exe has no console, so send all output to the log file.
    sys.stdout = sys.stderr = open(LOG_FILE, "w", encoding="utf-8", buffering=1)
    threading.Thread(target=exit_with_parent, args=(parent_pid,), daemon=True).start()

    from streamlit.web import bootstrap

    options = {
        "global.developmentMode": False,
        "server.address": "127.0.0.1",           # not reachable from other computers
        "server.port": port,
        "server.headless": True,
        "server.fileWatcherType": "none",
        "browser.gatherUsageStats": False,
        "client.toolbarMode": "viewer",          # hides the "Deploy" button
    }
    bootstrap.load_config_options(options)
    bootstrap.run(str(ROOT / "app.py"), False, [], options)


# ----------------------------------------------------------------------------
# The window process
# ----------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_server(server: subprocess.Popen, port: int) -> bool:
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline and server.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def main() -> None:
    import webview

    port = free_port()
    program = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, __file__]
    server = subprocess.Popen([*program, "--server", str(port), str(os.getpid())],
                              creationflags=subprocess.CREATE_NO_WINDOW)
    window = webview.create_window("Flight delay chat", html=STARTING_PAGE, width=1100, height=800)

    def show_chat() -> None:
        if wait_for_server(server, port):
            window.load_url(f"http://127.0.0.1:{port}")
        else:
            window.load_html(FAILED_PAGE)

    try:
        webview.start(show_chat)                 # returns when the window is closed
    finally:
        server.kill()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--server":
        run_server(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
