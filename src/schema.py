import json
from pydantic import BaseModel, Field, ValidationError

class PatchCall(BaseModel):
    file_path: str = Field(min_length=1)
    operation: str = Field(pattern="^(replace|insert|delete)$")
    line_start: int = Field(ge=1)
    replacement: str

def verify_output(raw_text: str) -> tuple[bool, str]:
    try:
        payload = json.loads(raw_text)
        PatchCall.model_validate(payload)
        return True, "OK"
    except (json.JSONDecodeError, ValidationError) as exc:
        return False, str(exc)
