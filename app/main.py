from fastapi import FastAPI

from app.config import settings
from app.database import check_database_connection
from app.services.speech.config import SUPPORTED_LANGUAGES
from app.routes.users import router as users_router
from app.routes.call import router as call_router
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
app = FastAPI(title=settings.app_name)

app.include_router(users_router)
app.include_router(call_router)
app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/call")
def get_call_page():
    return FileResponse("app/static/call.html")

@app.get("/")
async def root():
    return {"message": f"{settings.app_name} API is running"}


@app.get("/languages")
async def get_supported_languages():
    return [
        {"code": language.code, "name": language.display_name}
        for language in SUPPORTED_LANGUAGES.values()
    ]



@app.get("/health")
async def health_check():
    database_connected = check_database_connection()

    return {
        "status": "healthy" if database_connected else "unhealthy",
        "database": "connected" if database_connected else "disconnected",
    }
#.\cloudflared.exe tunnel --protocol http2 --url http://127.0.0.1:8000