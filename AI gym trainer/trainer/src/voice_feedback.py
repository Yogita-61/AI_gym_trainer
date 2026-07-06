"""
Voice Feedback Module
Speaks feedback messages without blocking the main thread.
"""
import queue
import threading
import pyttsx3


class VoiceFeedback:
    def __init__(self):
        self._q = queue.Queue()
        self._last = ""
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()

    def _worker(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        while True:
            text = self._q.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass
            self._q.task_done()

    def say(self, text: str):
        """Speak text only if queue is empty and text changed."""
        if text != self._last and self._q.empty():
            self._last = text
            self._q.put(text)

    def stop(self):
        self._q.put(None)
