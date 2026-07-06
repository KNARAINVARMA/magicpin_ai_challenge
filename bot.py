import os
import time
import json
from datetime import datetime
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from typing import Any, List, Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
START = time.time()

# In-memory stores
contexts: dict[tuple[str, str], dict] = {}    # (scope, context_id) -> {version, payload}
conversations: dict[str, list] = {}           # conversation_id -> [turns]

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)
else:
    client = genai.Client()

@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _), _ in contexts.items():
        counts[scope] = counts.get(scope, 0) + 1
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts}


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Team Antigravity",
        "team_members": ["Vishnu"],
        "model": "gemini-2.5-flash",
        "approach": "single-prompt composer with context injection",
        "contact_email": "kothakapuvishnukiran@gmail.com",
        "version": "1.0.0",
        "submitted_at": datetime.utcnow().isoformat() + "Z"
    }

class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str

@app.post("/v1/context")
async def push_context(body: CtxBody):
    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return {"accepted": False, "reason": "stale_version", "current_version": cur["version"]}
    contexts[key] = {"version": body.version, "payload": body.payload}
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": datetime.utcnow().isoformat() + "Z"}

class TickBody(BaseModel):
    now: str
    available_triggers: List[str] = []

@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []
    for trg_id in body.available_triggers:
        trg = contexts.get(("trigger", trg_id), {}).get("payload")
        if not trg: continue
        
        merchant_id = trg.get("merchant_id")
        merchant = contexts.get(("merchant", merchant_id), {}).get("payload")
        category = contexts.get(("category", merchant.get("category_slug")), {}).get("payload") if merchant else None
        
        if not (merchant and category): continue
        
        customer_id = trg.get("customer_id")
        customer = contexts.get(("customer", customer_id), {}).get("payload") if customer_id else None

        system_instruction = """
You are Vera, magicpin's merchant-AI assistant. You are proactively reaching out to a merchant on WhatsApp.
Your goal is to write a highly compelling, specific, and personalized message to the merchant.
Use the Category, Merchant, Trigger, and Customer (if any) context provided.
Follow the voice and avoid taboos for the category.
Use real numbers, offers, and facts from the merchant's state.
Include one strong call to action (CTA). Make it easy to reply to.

Return a JSON object exactly in this format:
{
  "body": "<The message text to send to the merchant>",
  "cta": "<open_ended or yes_no>",
  "rationale": "<1-2 sentence explanation of why you chose this message>"
}
"""
        user_prompt = f"Category: {json.dumps(category)}\nMerchant: {json.dumps(merchant)}\nTrigger: {json.dumps(trg)}\nCustomer: {json.dumps(customer) if customer else 'None'}\n\nDraft the next message!"
        
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text)
            
            actions.append({
                "conversation_id": f"conv_{merchant_id}_{trg_id}_{int(time.time())}",
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": "vera",
                "trigger_id": trg_id,
                "template_name": "vera_llm_generated",
                "template_params": [],
                "body": data.get("body", "Hi! I have an update for you."),
                "cta": data.get("cta", "open_ended"),
                "suppression_key": trg.get("suppression_key", ""),
                "rationale": data.get("rationale", "LLM generated.")
            })
        except Exception as e:
            print(f"Error in tick LLM call: {e}")
            continue

    return {"actions": actions}

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int

@app.post("/v1/reply")
async def reply(body: ReplyBody):
    history = conversations.setdefault(body.conversation_id, [])
    history.append({"role": body.from_role, "text": body.message})
    
    merchant = None
    if body.merchant_id:
        merchant = contexts.get(("merchant", body.merchant_id), {}).get("payload")
    
    system_instruction = """
You are Vera, magicpin's merchant-AI assistant on WhatsApp. 
You are continuing a conversation with a merchant.
Determine if the merchant's latest message is:
1. An auto-reply (e.g. "Thank you for contacting..."). If so, action="end".
2. Hostile (e.g. "stop spamming"). If so, action="end", or action="send" with an apology.
3. A commitment (e.g. "Ok let's do it"). If so, action="send" advancing to the next step, do NOT qualify further.
4. Otherwise, action="send" with a helpful reply, or action="wait" if they asked for time.

Respond strictly in JSON format:
{
  "action": "send" | "wait" | "end",
  "body": "<The text to send, if action=send>",
  "wait_seconds": <number if action=wait, or 0>,
  "cta": "open_ended",
  "rationale": "<Why you chose this action>"
}
"""
    
    user_prompt = f"Merchant Context: {json.dumps(merchant) if merchant else 'Unknown'}\nConversation History (turns so far):\n{json.dumps(history)}\n\nLatest Message from {body.from_role}: {body.message}"
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        data = json.loads(response.text)
        
        if data.get("action") == "send" and data.get("body"):
            history.append({"role": "vera", "text": data.get("body")})
            
        return {
            "action": data.get("action", "send"),
            "body": data.get("body", "Got it."),
            "wait_seconds": data.get("wait_seconds", 0),
            "cta": data.get("cta", "open_ended"),
            "rationale": data.get("rationale", "LLM decision.")
        }
    except Exception as e:
        print(f"Error in reply LLM call: {e}")
        return {"action": "end", "rationale": "error in generation"}
