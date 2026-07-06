"""
voice_feedback.py
Non-blocking TTS with male/female voice selection.
"""
import queue, threading, pyttsx3


class VoiceFeedback:
    def __init__(self, gender: str = "female", rate: int = 155):
        self._queue  = queue.Queue()
        self._last   = ""
        self._gender = gender.lower()
        self._rate   = rate
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()

    def _worker(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self._rate)

        # Select voice by gender
        voices = engine.getProperty("voices")
        chosen = None
        for v in voices:
            name = v.name.lower()
            if self._gender == "female" and any(w in name for w in ["female","zira","hazel","susan","karen","samantha"]):
                chosen = v.id
                break
            if self._gender == "male" and any(w in name for w in ["male","david","mark","daniel","alex","george"]):
                chosen = v.id
                break
        # Fallback: pick by index (0=male, 1=female on most systems)
        if chosen is None and voices:
            chosen = voices[1].id if self._gender == "female" and len(voices) > 1 else voices[0].id
        if chosen:
            engine.setProperty("voice", chosen)

        while True:
            text = self._queue.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass
            self._queue.task_done()

    def say(self, text: str):
        if text and text != self._last and self._queue.empty():
            self._last = text
            self._queue.put(text)

    def stop(self):
        self._queue.put(None)
