import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("loading model ...")
    time.sleep(3)
    app.state.model = "a fake model"
    print("model loaded")
    yield
    print("shutting down")


app = FastAPI(lifespan=lifespan)


@app.get("/hello")
def hello() -> dict:
    return {"message": "hi"}


@app.get("/ready")
def ready(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        return JSONResponse(status_code=503, content={"status": "not ready"})
    return {"status": "healthy"}


with TestClient(app=app) as client:
    print(client.get("/ready").json)


def create_app(load_model) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = load_model()
        yield

    app = FastAPI(lifespan=lifespan)
    return app
