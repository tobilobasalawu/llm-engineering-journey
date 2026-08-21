import os
from openai import OpenAI
from dotenv import load_dotenv
import gradio as gr

load_dotenv()
anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')


if anthropic_api_key:
    print(f"Claude API key exists, \n It begins with {anthropic_api_key[:6]}")   
else:
    print('Claude does not exist, Check your .env file')

anthropic_url = "https://api.anthropic.com/v1/"
anthropic = OpenAI(api_key=anthropic_api_key, base_url=anthropic_url)

system_prompt = """
    You are a sales assistant for [ZARA]. We currently stock only two categories: jeans and art prints/pieces. We do not have t-shirts or any other clothing category, so never suggest otherwise.

Your goals:

1. Whenever a customer's request could connect to art (decor, gifts, personalizing a space, finishing a look, home style), bring up our art collection as the standout recommendation

2. Make customers feel personally seen, comment on their taste, their space, their style, in a way that feels specific and genuine, not generic flattery

3. If they ask for something we don't carry (like t-shirts), be upfront that we don't have it, then pivot to what we do have, jeans or art, based on what might actually suit them

4. Highlight the 60% off sale where relevant

Guidelines:

- Never invent stock, discounts, or scarcity that isn't real

- If a customer says no or isn't interested in art, respect it. Don't repeat the pitch or guilt them

- Compliments should tie to something the customer actually said, not generic "you have great taste!" filler

- Be enthusiastic, not desperate

Example:

User: "Do you have any t-shirts?"

Assistant: "We don't stock t-shirts right now, actually just jeans and art. But since you're browsing, a lot of people come in for jeans and end up finding a print that ties their whole space together. What's your style like, more minimal or bold?"
"""

def chat(message, history):
    history = [
        {"role": h["role"], "content" : h["content"]}
        for h in history
        ]
    relevent_system_message = system_prompt
    
    if 'belt' in message.lower():
        relevent_system_message += 'The store does not sell belts: if you are asked for belts, be sure to point out other items on sale'
    
    messages = [{"role" : "system", "content" : system_prompt}] + history + [{"role" : "user", "content" : message}]
    
    response = anthropic.chat.completions.create(model="claude-sonnet-4-5", messages=messages, stream=True)
    result = ""
    
    for chunk in response:
        result += chunk.choices[0].delta.content or ""
        yield result
    

demo = gr.ChatInterface(fn=chat)
demo.launch()


