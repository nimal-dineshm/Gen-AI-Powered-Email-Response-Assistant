import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from evaluation.realtime import evaluate_reply
from generation.config import REPO_ROOT, RESULTS_DIR
from generation.generator import generate_reply

app = FastAPI(
    title="AI Email Reply API",
    description="Backend for AI Email Suggested Response System",
    version="2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmailRequest(BaseModel):
    email: str
    tone: str = "Professional"
    length: str = "medium"
    additional_instruction: str = ""
    api_key: str = ""
    use_retrieval: bool = True


class EvaluateRequest(BaseModel):
    incoming_email: str
    reply: str
    requested_tone: str = "Professional"
    requested_length: str = "medium"
    api_key: str = ""


@app.get("/api/health")
def health():
    return {"status": "running", "project": "Gen-AI Email Suggested Response System"}


@app.post("/generate")
def generate(req: EmailRequest):
    result = generate_reply(
        email=req.email,
        tone=req.tone,
        length=req.length,
        additional_instruction=req.additional_instruction,
        api_key=req.api_key,
        use_retrieval=req.use_retrieval,
    )

    if not result.get("success"):
        return result

    evaluation = evaluate_reply(
        incoming_email=req.email,
        reply=result["reply"],
        tone=req.tone,
        length=req.length,
        api_key=req.api_key,
    )

    result["evaluation"] = evaluation if evaluation.get("success") else None
    return result


@app.post("/evaluate")
def evaluate(req: EvaluateRequest):
    return evaluate_reply(
        incoming_email=req.incoming_email,
        reply=req.reply,
        tone=req.requested_tone,
        length=req.requested_length,
        api_key=req.api_key,
    )


@app.get("/results-summary")
def results_summary():
    summary_path = RESULTS_DIR / "summary.json"

    if not summary_path.exists():
        return {
            "success": False,
            "error": "No evaluation report yet. Run the offline batch pipeline "
            "(generation.batch_generate -> evaluation.evaluate_local -> "
            "evaluation.llm_judge -> evaluation.merge_scores) to generate one.",
        }

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    return {"success": True, **summary}


app.mount("/", StaticFiles(directory=str(REPO_ROOT / "frontend"), html=True), name="frontend")
