from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from .routes import router, error

app = FastAPI()
app.include_router(router, prefix="/v1")
app.include_router(router, prefix="/api/v1")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    first = exc.errors()[0]
    location = first["loc"]
    param = str(location[1]) if len(location) > 1 else None
    return error(first["msg"], param=param)
