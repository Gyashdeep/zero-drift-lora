import os, json, time
from groq import Groq
from schema import verify_output

client = Groq(api_key=os.environ["GROQ_API_KEY"])

PROMPTS = [
    "In app.py, replace line 10 with DEBUG = False",
    "In config.py, insert TIMEOUT = 30 at line 5",
    "In main.py, delete line 22",
    "In auth.py, replace line 14 with return user is not None",
    "In db.py, insert import sqlite3 at line 1",
    "In utils.py, replace line 8 with return text.strip().lower()",
    "In api.py, replace line 45 with status_code = 200",
    "In test.py, delete line 3",
    "In model.py, insert lr = 0.001 at line 12",
    "In server.py, replace line 19 with port = 8000",
]

SYSTEM = (
    "You are a code-patch compiler. Return ONLY valid JSON with keys: "
    "file_path, operation (replace|insert|delete), line_start (integer >= 1), replacement (string)."
)

rows = []
for p in PROMPTS:
    resp = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": p},
        ],
    )
    text = resp.choices[0].message.content or ""
    ok, reason = verify_output(text)
    if ok:
        rows.append({"prompt": p, "completion": text})
        print("PASS:", p)
    else:
        print("FAIL:", p, "->", reason)
    time.sleep(0.2)

split = int(len(rows) * 0.8)
with open("data/train_sft.jsonl", "w", encoding="utf-8") as f:
    for r in rows[:split]:
        f.write(json.dumps(ra) + "\n")

with open("data/eval_gold.jsonl", "w", encoding="utf-8") as f:
    for r in rows[split:]:
        f.write(json.dumps(r) + "\n")

print(f"\nDone! Saved {split} train rows and {len(rows)-split} test rows.")
