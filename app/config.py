# app/config.py
import os

class Settings:
    MODEL_PATH: str = os.getenv(
        "TABLE_SVC_MODEL_PATH",
        "models/table_type_identification.pt",
    )
    DEVICE: str = os.getenv("TABLE_SVC_DEVICE", "cpu")
    LOG_LEVEL: str = os.getenv("TABLE_SVC_LOG_LEVEL", "INFO")

settings = Settings()