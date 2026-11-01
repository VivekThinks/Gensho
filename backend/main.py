from fastapi import FastAPI

#FASTAPI app
app = FastAPI(
    title="Gensho API",
    description="AI-powered manga and manhwa translation platform",
    version="0.1.0"
)

#API end point
@app.get("/")
def home():
    return {
        "message": "Welcome to Panelix!",
        "status": "running"
    }