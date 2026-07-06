"""Start the face recognition server:  python run.py"""
import uvicorn

from app.config import AppConfig

if __name__ == "__main__":
    cfg = AppConfig.load()
    print()
    print(f"  Real-Time Face Recognition")
    print(f"  Open http://{cfg.host}:{cfg.port} in your browser")
    print()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, log_level="info")
