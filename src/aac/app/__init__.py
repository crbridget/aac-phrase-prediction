"""The web app: an iPad-style keyboard that shows predictions as she types.

    static/index.html   the page: message bar, Speak button, core words,
                        suggestion buttons, keyboard (plain HTML/JS)
    schemas.py          the API's request and response shapes
    server.py           the FastAPI app: serves the page, /api/predict, /api/log
    build.py            loads the data and builds the predictor, in one of
                        two modes: private (her messages) or public (no
                        private data, safe to show anyone)
    usage.py            the optional SQLite log of real use (--log)

Run it with scripts/demo.py.
"""
