import gradio as gr
from src.chatbot import chat_with_bot


def respond(message, history):
    response = chat_with_bot(message)
    history.append((message, response))
    return "", history


with gr.Blocks(title="RAG Chatbot") as demo:

    gr.Markdown(
        """
        # 📘 Context-Aware RAG Chatbot  
        Built using LangChain + FAISS + HuggingFace  
        """
    )

    chatbot = gr.Chatbot(height=500)

    msg = gr.Textbox(
        placeholder="Ask something from the knowledge base..."
    )

    send = gr.Button("Send")
    clear = gr.Button("Clear")

    state = gr.State([])

    msg.submit(respond, [msg, state], [msg, chatbot])
    send.click(respond, [msg, state], [msg, chatbot])

    clear.click(lambda: ("", []), None, [msg, chatbot])

demo.launch()