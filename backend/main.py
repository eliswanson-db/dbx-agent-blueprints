import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routers import approaches, chat, benchmark, traces, eval_dataset, config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "AgentBench API starting — catalog=%s schema=%s",
        os.getenv("CATALOG", "agentbench"),
        os.getenv("SCHEMA", "clinical_trials"),
    )
    yield


app = FastAPI(title="AgentBench API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_app = FastAPI()
api_app.include_router(approaches.router)
api_app.include_router(chat.router)
api_app.include_router(benchmark.router)
api_app.include_router(traces.router)
api_app.include_router(eval_dataset.router)
api_app.include_router(config.router)

app.mount("/api", api_app)

static_dir = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
if os.path.isdir(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
