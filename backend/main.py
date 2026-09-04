from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Long-Term Memory AI",
    description="AI assistant with usage-aware long-term memory",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "Long-Term Memory AI backend is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }
