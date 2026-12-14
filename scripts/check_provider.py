import os, json, time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from openai import OpenAI
from bond_trade_extractor import pipeline
from bond_trade_extractor.pipeline import ExtractionResult

client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
MODEL = os.environ.get("MODEL_NAME", "openai/gpt-oss-120b")

raw = (ROOT / "testFiles" / "chat_real_world.json").read_bytes().decode(
    "utf-8",
    "replace",
)
msgs = pipeline.parse_raw_chat_content(raw, return_report=True)[0]
contexts = pipeline.group_into_trade_contexts(msgs)
contexts.sort(key=lambda c: len(c["snippet_text"]))
picked = [contexts[len(contexts) // 2], contexts[-1]]   # a medium one and the largest one
schema = json.dumps(ExtractionResult.model_json_schema(), separators=(",", ":"))

for ctx in picked:
    prompt = (pipeline._extraction_prompt(ctx["snippet_text"])
              + "\n\nReturn ONE JSON object matching this JSON schema, nothing else:\n" + schema)
    for effort in ("low", "medium"):
        t = time.time()
        r = client.chat.completions.create(
            model=MODEL, temperature=0, max_completion_tokens=4000,
            response_format={"type": "json_object"},
            extra_body={"reasoning_effort": effort},
            messages=[{"role": "user", "content": prompt}],
        )
        sec = round(time.time() - t, 1)
        u = r.usage
        rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)
        text = r.choices[0].message.content or ""
        try:
            deals = ExtractionResult.model_validate(json.loads(text)).model_dump()["deals"]
            ok = True
        except Exception as e:
            deals, ok = [], False
            print("   parse error:", str(e)[:150])
        print(f"snippet_chars={len(ctx['snippet_text'])} effort={effort} time={sec}s "
              f"prompt={u.prompt_tokens} completion={u.completion_tokens} reasoning={rt} "
              f"valid={ok} deals={len(deals)}")
        for d in deals[:4]:
            print("     ", d.get("status"), "|", d.get("bond_identity_text"), "|", d.get("ytm"), "|", d.get("quantity_text"))