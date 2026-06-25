"""Environment settings for backend."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = Field(
        default="sqlite:///./data/events.db",
        validation_alias="DATABASE_URL",
    )
    telegram_bot_token: str | None = Field(default=None, validation_alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str | None = Field(default=None, validation_alias="TELEGRAM_CHAT_ID")
    twilio_account_sid: str | None = None
    twilio_auth_token: str | None = None
    twilio_whatsapp_from: str | None = None  # whatsapp:+14155238886
    whatsapp_alert_to: str | None = None  # whatsapp:+628...
    whatsapp_provider: str = "twilio"  # twilio | http_webhook
    whatsapp_webhook_url: str | None = None
    whatsapp_webhook_token: str | None = None


settings = Settings()
