"""The FastAPI app: serves the page and answers predictions.

    GET  /              the page (static/index.html)
    GET  /api/health    is it up, and which mode and setup it runs
    POST /api/predict   {words, partial, k} -> {core, suggestions, ms}
    POST /api/log       save one finished message's taps (only with --log)
    GET  /api/usage     totals from the log: real savings and speed (only with --log)

create_app() takes an already-built predictor, so tests can pass a tiny fake
one and never load a model or any data.

With a token (for opening it on an iPad over home Wi-Fi), every request must
carry it as ?t=<token>; anything else gets 403.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from ..evaluation.harness import CORE_WORDS
from ..evaluation.predictors import Predictor
from ..text import units
from .schemas import Health, LogRequest, PredictRequest, PredictResponse, SuggestionOut, UsageSummary
from .usage import UsageLog

PAGE = Path(__file__).parent / "static" / "index.html"


def create_app(predictor: Predictor, mode: str, phrases: int = 0,
               token: str | None = None, usage: UsageLog | None = None) -> FastAPI:
    """The app around one predictor. mode and phrases are reported by /api/health.

    usage: where to log her messages; None (the default) logs nothing.
    """
    app = FastAPI(title="AAC phrase prediction", docs_url="/api/docs" if not token else None)
    lock = threading.Lock()  # the LM keeps state between calls: one prediction at a time

    def check_token(request: Request):
        if token and request.query_params.get("t") != token:
            raise HTTPException(status_code=403, detail="forbidden")

    @app.get("/", dependencies=[Depends(check_token)], include_in_schema=False)
    def page():
        return FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    @app.get("/api/health", response_model=Health, dependencies=[Depends(check_token)])
    def health():
        return Health(status="ok", mode=mode, setup=predictor.name, phrases=phrases,
                      logging=usage is not None)

    def require_log():
        if usage is None:
            raise HTTPException(status_code=404, detail="logging is off (start with --log)")

    @app.post("/api/log", status_code=201, dependencies=[Depends(check_token), Depends(require_log)])
    def log_message(msg: LogRequest):
        return {"id": usage.record(msg)}

    @app.get("/api/usage", response_model=UsageSummary,
             dependencies=[Depends(check_token), Depends(require_log)])
    def usage_summary():
        return usage.summary()

    @app.post("/api/predict", response_model=PredictResponse, dependencies=[Depends(check_token)])
    def predict(req: PredictRequest):
        # same normalizing as the training data: lowercase words and numbers only
        context = units(" ".join(req.words))
        partial = re.sub(r"[^a-z0-9']", "", req.partial.lower())
        start = time.perf_counter()
        with lock:
            suggestions = predictor.predict(context, partial, req.k)[:req.k]
        ms = (time.perf_counter() - start) * 1000
        return PredictResponse(
            core=list(CORE_WORDS),
            suggestions=[SuggestionOut(text=s.text, insert=list(s.units),
                                       phrase=len(s.units) > 1 or s.text.lower() != s.units[0])
                         for s in suggestions],
            ms=round(ms, 1),
        )

    return app
