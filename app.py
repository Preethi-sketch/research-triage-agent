import os
import tempfile
import uuid
import gradio as gr
from agent import build_triage_brief, run_triage_agent


def run_demo(
    topic: str,
    depth_label: str,
    max_steps: int,
    simulate_web_failure: bool,
) -> tuple[str, str | None]:
    clean_topic = (topic or "").strip()
    if not clean_topic:
        msg = "Please enter a research topic above and click **Generate Research & Notes**."
        return msg, None

    depth = "quick" if "Quick" in (depth_label or "") else "thorough"
    brief_id = f"NOTES-{uuid.uuid4().hex[:6].upper()}"
    state = run_triage_agent(
        brief_id=brief_id,
        topic=clean_topic,
        max_steps=int(max_steps),
        resume=False,
        simulate_web_failure=simulate_web_failure,
        depth=depth,
    )
    markdown_notes = build_triage_brief(state)

    safe_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in clean_topic.lower()).strip("_") or "study_notes"
    tmp_dir = tempfile.gettempdir()
    file_path = os.path.join(tmp_dir, f"{safe_slug}_{brief_id}.md")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(markdown_notes)

    return markdown_notes, file_path


with gr.Blocks(title="Research & Triage Agent") as demo:
    gr.Markdown(
        "# Research & Triage Agent\n"
        "Enter any research topic to explore multiple angles, gather information with automatic "
        "local fallback and error logging, and generate structured study notes or a triage brief."
    )

    with gr.Row():
        topic_input = gr.Textbox(
            label="Research Topic",
            placeholder="e.g., supernova, agent memory, evaluation harness, or photosynthesis",
            value="supernova",
        )
        depth_selector = gr.Radio(
            choices=["Thorough Study Notes", "Quick Triage Brief"],
            value="Thorough Study Notes",
            label="Output Mode",
        )

    with gr.Row():
        max_steps_slider = gr.Slider(
            minimum=1,
            maximum=8,
            value=5,
            step=1,
            label="Max Sub-Questions / Steps (tests step-cap protection if < 3)",
        )
        fallback_checkbox = gr.Checkbox(
            value=False,
            label="Simulate External Search Timeout (tests fallback & error logging)",
        )

    run_btn = gr.Button("Generate Research & Notes", variant="primary")
    output_md = gr.Markdown(label="Generated Study Notes")
    download_file = gr.File(label="Download Notes (.md)")

    gr.Examples(
        examples=[
            ["supernova", "Thorough Study Notes", 5, False],
            ["agent memory", "Thorough Study Notes", 5, False],
            ["evaluation harness", "Quick Triage Brief", 6, True],
            ["agent failure modes", "Quick Triage Brief", 1, False],
        ],
        inputs=[topic_input, depth_selector, max_steps_slider, fallback_checkbox],
    )

    run_btn.click(
        fn=run_demo,
        inputs=[topic_input, depth_selector, max_steps_slider, fallback_checkbox],
        outputs=[output_md, download_file],
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
