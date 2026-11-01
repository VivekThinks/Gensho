
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Gensho API",
    description="AI-powered manga and manhwa translation agent",
    version="0.1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Welcome to Gensho!",
        "status": "running"
    }


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):

    # Check the file extension
    allowed_extensions = {".png", ".jpg", ".jpeg", ".webp"}

    filename = file.filename or ""
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file extension."
        )

    # Read the uploaded file
    contents = await file.read()

    # Limit uploads to 10 MB
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 10 MB."
        )

    # Verify that the file is a valid image
    try:
        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(BytesIO(contents))

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    # Return image information
    return {
        "message": "Image uploaded successfully!",
        "filename": filename,
        "format": image.format,
        "width": image.width,
        "height": image.height,
        "status": "ready"
    }
