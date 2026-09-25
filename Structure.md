Voice Agent Structure

Everything lives in one file: src/agent.py:

What				Location
System prompt (full text)	src/agent.py:62 — (~62–179)
Prompt injection		src/agent.py:185 —
Opening greetings (BN/EN)	src/agent.py:36-37
STT keyterms			src/agent.py:39-50
LLM (agent-level)		src/agent.py:184 — (model="google/gemma-4-31b-it")
Session models (AgentSession)	src/agent.py:296-316: 
				STT deepgram/nova-3:multi (298), 
				LLM google/gemma-4-31b-it (303), 
				TTS cartesia/sonic-3.5 + 
				Pooja voice + 
				language="bn" (306-311), 
				turn/interruption handling (311)
Noise cancellation		src/agent.py:325 — ai_coustics QUAIL_VF_S
