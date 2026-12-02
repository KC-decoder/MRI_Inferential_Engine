import json
import logging
import os
import time


class JsonFormatter(logging.Formatter):
    def format(self, r):
        msg = r.getMessage()
        try:
            payload = json.loads(msg)
            if not isinstance(payload, dict):
                payload = {"message": msg}
        except (json.JSONDecodeError, TypeError):
            payload = {"message": msg}
        base = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(r.created)), "level": r.levelname,
                "logger": r.name}
        if r.exc_info:
            base["exc"] = self.formatException(r.exc_info)
        return json.dumps({**base, **payload}, default=str)


def setup_logging():
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
