"""
FastAPI endpoint for the log processor.

Exposes a single POST endpoint that accepts a log file upload
and returns all flagged transactions as JSON.
"""

import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from loguru import logger
from pydantic import BaseModel

from log_processor import LogProcessor


# response models
class FlaggedTransaction(BaseModel):
    user: str
    amount: float
    status: str


class AnalyzeLogsResponse(BaseModel):
    total_flagged: int
    flagged_transactions: list[FlaggedTransaction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Log Processor API",
    description="Upload a log file and get back flagged high-value error transactions.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyze-logs", response_model=AnalyzeLogsResponse)
async def analyze_logs(file: UploadFile = File(...)):
    """
    Upload a .txt or .log file and get back all flagged transactions.
    Flagged = ERROR line with amount > 10,000.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    if not file.filename.endswith((".txt", ".log")):
        raise HTTPException(status_code=415, detail="Only .txt and .log files accepted.")

    logger.info(f"Received file: {file.filename}")

    tmp_path = None
    try:
        # write the upload to a temp file so we can stream it with LogProcessor
        with tempfile.NamedTemporaryFile(delete=False, suffix=".log", mode="wb") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        results = LogProcessor(tmp_path).get_results()

        logger.info(f"{file.filename} → {len(results)} flagged")

        return AnalyzeLogsResponse(
            total_flagged=len(results),
            flagged_transactions=results,
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        logger.error(f"Error processing file: {e}")
        raise HTTPException(status_code=500, detail="Something went wrong during processing.")

    finally:
        # clean up temp file no matter what
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)