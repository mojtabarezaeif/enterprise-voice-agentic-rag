import gradio as gr
from src.rag.agentic_graph import AgenticRAGPipeline
from src.audio.voice_pipeline import VoicePipeline

# Initialize RAG and Voice pipelines
print("Initializing Enterprise Voice RAG System...")
rag_pipeline = AgenticRAGPipeline()
voice_pipeline = VoicePipeline(whisper_model_size="base")


def process_voice_or_text(audio_file, text_input):
    """Processes either microphone input (audio) or text input."""
    query = ""
    
    # 1. Speech-to-Text if audio is provided
    if audio_file is not None:
        query = voice_pipeline.speech_to_text(audio_file)
    elif text_input:
        query = text_input.strip()

    if not query:
        return "Please provide an audio recording or text query.", None

    # 2. Run Agentic RAG Pipeline
    result = rag_pipeline.run(query)
    answer = result["answer"]
    grounded = result["grounded"]

    response_text = f"**Query:** {query}\n\n**Answer:** {answer}\n\n🛡️ **Grounded (No Hallucination):** {grounded}"

    # 3. Text-to-Speech response generation
    lang = "fa" if any(ord(c) >= 0x0600 and ord(c) <= 0x06FF for c in answer) else "en"
    audio_output_path = voice_pipeline.text_to_speech(answer, output_path="response_audio.mp3", lang=lang)

    return response_text, audio_output_path


# Build Gradio UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎙️ Enterprise Voice-Enabled Agentic RAG Assistant")
    gr.Markdown(
        "Ask questions about company policies using your **Voice** or **Text**. "
        "The system uses Hybrid Search, LangGraph Agentic RAG, Hallucination Auditing, and Edge-TTS."
    )

    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(sources=["microphone"], type="filepath", label="Speak your question")
            text_input = gr.Textbox(label="Or type your question here", placeholder="e.g., سقف مرخصی استعلاجی چقدر است؟")
            submit_btn = gr.Button("Submit Query", variant="primary")

        with gr.Column():
            output_text = gr.Markdown(label="Assistant Response & Audit")
            audio_output = gr.Audio(label="Voice Response", autoplay=True)

    submit_btn.click(
        fn=process_voice_or_text,
        inputs=[audio_input, text_input],
        outputs=[output_text, audio_output]
    )

if __name__ == "__main__":
    demo.launch(share=True, debug=True)
