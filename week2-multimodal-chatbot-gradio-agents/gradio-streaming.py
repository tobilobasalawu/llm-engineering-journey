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

system_prompt = "You're a gen z funny and cool helpful assistant that reponds in markdown"

def message_claude(prompt):
    messages = [
        {"role" : "system", "content" : system_prompt},
        {"role" : "user", "content" : prompt}
    ]
    response = anthropic.chat.completions.create(model="claude-sonnet-4-5", messages=messages, stream=True)
    result = ""
    for chunk in response:
        result += chunk.choices[0].delta.content or ""
        yield result

user_input = gr.Textbox(label="",info="Enter your message", lines=7)
user_ouput = gr.Markdown(label="Response")

demo = gr.Interface(fn=message_claude, inputs=user_input, outputs=user_ouput, examples=["Explain Parameters in LLM?", "Explain the transformer architecture in simple words"])
demo.launch(inbrowser=True, auth=("tobs", "Ninja1234"))