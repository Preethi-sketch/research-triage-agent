import os
import uuid
import gradio as gr
from agent import build_triage_brief, run_triage_agent


def run_demo(topic: str, max_steps: int, simulate_web_failure: bool) -> str:
    clean_topic = (topic or "").strip()
    if not clean_topic:
        return "Please enter a research topic above and click **Run Triage Agent**."

    brief_id = f"DEMO-{uuid.uuid4().hex[:6].upper()}"
    state = run_triage_agent(
        brief_id=brief_id,
        topic=clean_topic,
        max_steps=int(max_steps),
        resume=False,
        simulate_web_failure=simulate_web_failure,
    )
    return build_triage_brief(state)


with gr.Blocks(title="Research & Triage Agent") as demo:
    gr.Markdown(
        "# Research & Triage Agent\n"
        "Enter any research topic to break it into sub-questions, gather findings with "
        "automatic fallback to a local knowledge base, and generate a structured triage brief."
    )

    with gr.Row():
        topic_input = gr.Textbox(
            label="Research Topic",
            placeholder="e.g., agent memory, evaluation harness, or quantum error correction",
            value="agent memory",
        )

    with gr.Row():
        max_steps_slider = gr.Slider(
            minimum=1,
            maximum=6,
            value=6,
            step=1,
            label="Max Steps Allowed (tests step-cap protection if < 3)",
        )
        fallback_checkbox = gr.Checkbox(
            value=False,
            label="Simulate External Search Timeout (tests fallback & error logging)",
        )

    run_btn = gr.Button("Run Triage Agent", variant="primary")
    output_md = gr.Markdown(label="Generated Triage Brief")

    gr.Examples(
        examples=[
            ["agent memory", 6, False],
            ["evaluation harness", 6, True],
            ["agent failure modes", 1, False],
        ],
        inputs=[topic_input, max_steps_slider, fallback_checkbox],
    )

    run_btn.click(
        fn=run_demo,
        inputs=[topic_input, max_steps_slider, fallback_checkbox],
        outputs=output_md,
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
