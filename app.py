"""Arabic RTL Gradio app for swapping characters inside video scenes using reference images."""

from __future__ import annotations

import argparse
import inspect
import os
from typing import List

import gradio as gr

import engine

CUSTOM_CSS = """
.gradio-container {
    direction: rtl;
    text-align: right;
    font-family: "Tajawal", "Cairo", "Segoe UI", Tahoma, Arial, sans-serif;
    max-width: 1220px !important;
    margin: 0 auto !important;
}
.hero-box {
    background: linear-gradient(135deg, #1d4ed8 0%, #6d28d9 100%);
    color: #ffffff;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.hero-box h1 {
    color: #ffffff !important;
    margin: 0 0 6px 0 !important;
    font-size: 1.7rem !important;
}
.hero-box p {
    color: #e5e7eb !important;
    margin: 0 !important;
    font-size: 0.98rem !important;
}
.status-badge {
    border-radius: 10px;
    padding: 10px 14px;
    background: rgba(59, 130, 246, 0.12);
    border: 1px solid rgba(59, 130, 246, 0.35);
    margin-bottom: 10px;
    font-size: 0.92rem;
}
.note-box {
    border-radius: 10px;
    padding: 12px 14px;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.4);
    font-size: 0.9rem;
    margin-bottom: 10px;
}
.rtl-note p, .rtl-note li {
    text-align: right;
}
input[type="number"], textarea, input[type="text"] {
    direction: auto;
}
"""

TARGET_MODE_MAP = {
    "الشخصية الرئيسية (الأكبر في المشهد)": "largest",
    "شخصية محددة (حسب الرقم بعد التحليل)": "index",
    "جميع الشخصيات في المشهد": "all",
}


def _extract_file_paths(files) -> List[str]:
    if not files:
        return []
    paths = []
    for item in files:
        if isinstance(item, str):
            paths.append(item)
        elif hasattr(item, "name"):
            paths.append(item.name)
        elif isinstance(item, dict) and "name" in item:
            paths.append(item["name"])
    return paths


def _check_consent(consent: bool):
    if not consent:
        raise gr.Error("يرجى تأكيد أنك تملك الحق أو الإذن باستخدام الصور والفيديو قبل البدء.")


def on_analyze_scene(video_path, preview_sec):
    try:
        img, msg = engine.analyze_video_scene(video_path, float(preview_sec or 0.0))
        return img, msg
    except Exception as exc:
        raise gr.Error(str(exc))


def on_swap_video(
    video_path,
    ref_files,
    target_mode_label,
    face_index,
    preview_sec,
    similarity_threshold,
    start_sec,
    end_sec,
    sharpen,
    blend_strength,
    use_gfpgan,
    consent,
    progress=gr.Progress(),
):
    _check_consent(consent)
    try:
        refs = _extract_file_paths(ref_files)
        mode = TARGET_MODE_MAP.get(target_mode_label, "largest")

        def cb(val: float, text: str):
            progress(val, desc=text)

        out_video, summary = engine.swap_video_character(
            video_path=video_path,
            ref_files=refs,
            target_mode=mode,
            face_index=int(face_index or 1),
            preview_sec=float(preview_sec or 0.0),
            similarity_threshold=float(similarity_threshold),
            start_sec=float(start_sec or 0.0),
            end_sec=float(end_sec or 0.0),
            sharpen=float(sharpen),
            blend_strength=float(blend_strength),
            use_gfpgan=bool(use_gfpgan),
            progress_cb=cb,
        )
        return out_video, summary
    except Exception as exc:
        raise gr.Error(str(exc))


def on_swap_image(
    target_image,
    ref_files,
    target_mode_label,
    face_index,
    sharpen,
    blend_strength,
    use_gfpgan,
    consent,
):
    _check_consent(consent)
    try:
        refs = _extract_file_paths(ref_files)
        mode = TARGET_MODE_MAP.get(target_mode_label, "largest")
        out_img, msg = engine.swap_image_character(
            target_image=target_image,
            ref_files=refs,
            target_mode=mode,
            face_index=int(face_index or 1),
            sharpen=float(sharpen),
            blend_strength=float(blend_strength),
            use_gfpgan=bool(use_gfpgan),
        )
        return out_img, msg
    except Exception as exc:
        raise gr.Error(str(exc))


def on_full_body_swap(
    video_path,
    ref_files,
    prompt,
    num_frames,
    resolution_label,
    steps,
    guidance_scale,
    conditioning_scale,
    mask_dilate,
    seed,
    consent,
    progress=gr.Progress(),
):
    _check_consent(consent)
    try:
        refs = _extract_file_paths(ref_files)
        res_map = {
            "أفقي 480p (832x480)": (832, 480),
            "عمودي ريلز 480p (480x832)": (480, 832),
            "مربع سريع (512x512)": (512, 512),
        }
        width, height = res_map.get(resolution_label, (832, 480))

        def cb(val: float, text: str):
            progress(val, desc=text)

        out_video, mask_preview, info = engine.replace_full_character_wan_vace(
            video_path=video_path,
            ref_files=refs,
            prompt=prompt,
            num_frames=int(num_frames),
            width=width,
            height=height,
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            conditioning_scale=float(conditioning_scale),
            mask_dilate=int(mask_dilate),
            seed=int(seed),
            progress_cb=cb,
        )
        return out_video, mask_preview, info
    except Exception as exc:
        raise gr.Error(str(exc))


def build_ui():
    device_status = (
        "⚡ الجهاز المكتشف: كرت شاشة GPU (CUDA) مفعّل — المعالجة ستكون سريعة!"
        if engine.has_cuda()
        else "ℹ️ الجهاز المكتشف: معالج CPU فقط — مناسب للصور والمقاطع القصيرة، ولتبديل الفيديو بسرعة يُنصح بتفعيل GPU T4 في Google Colab."
    )

    blocks_kwargs = {"title": "مبدّل الشخصيات في الفيديو"}
    launch_style_kwargs = {}
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    theme_obj = gr.themes.Soft(primary_hue="blue", secondary_hue="violet")

    if "theme" in blocks_sig:
        blocks_kwargs["theme"] = theme_obj
    else:
        launch_style_kwargs["theme"] = theme_obj

    if "css" in blocks_sig:
        blocks_kwargs["css"] = CUSTOM_CSS
    else:
        launch_style_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="hero-box">
                <h1>🎬 مبدّل الشخصيات في مشاهد الفيديو</h1>
                <p>ارفع فيديو المشهد + صورة مرجعية أو أكثر لشخصيتك الجديدة، واستبدل الشخصية مجانًا مع الحفاظ على الصوت والحركة.</p>
            </div>
            """
        )
        gr.HTML(f'<div class="status-badge">{device_status}</div>')

        with gr.Tabs():
            # ---------------------------------------------------------------
            # Tab 1: Fast Video Character/Face Swap (InsightFace)
            # ---------------------------------------------------------------
            with gr.TabItem("🎥 تبديل الشخصية في الفيديو (سريع)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        vid_input = gr.Video(label="1) فيديو المشهد الأصلي")
                        vid_refs = gr.File(
                            label="2) صور مرجعية للشخصية الجديدة (صورة أو أكثر لنفس الشخص)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        with gr.Accordion("تحديد أي شخصية تُستبدل (اختياري)", open=True):
                            preview_sec = gr.Slider(
                                minimum=0.0,
                                maximum=60.0,
                                value=0.0,
                                step=0.5,
                                label="وقت إطار المعاينة (بالثواني)",
                            )
                            analyze_btn = gr.Button("🔍 تحليل المشهد وإظهار أرقام الشخصيات")
                            vid_target_mode = gr.Radio(
                                choices=list(TARGET_MODE_MAP.keys()),
                                value="الشخصية الرئيسية (الأكبر في المشهد)",
                                label="من الذي تريد تبديله؟",
                            )
                            vid_face_idx = gr.Number(
                                value=1,
                                precision=0,
                                minimum=1,
                                label="رقم الشخصية (#1 هو الأكبر)",
                            )
                            vid_sim_thresh = gr.Slider(
                                minimum=0.15,
                                maximum=0.75,
                                value=0.35,
                                step=0.05,
                                label="حساسية تتبّع الشخصية (عند اختيار رقم محدد)",
                            )

                        with gr.Accordion("إعدادات القص والجودة", open=False):
                            with gr.Row():
                                vid_start = gr.Number(value=0.0, minimum=0.0, label="بداية المقطع (ثانية)")
                                vid_end = gr.Number(value=0.0, minimum=0.0, label="نهاية المقطع (0 = كامل الفيديو)")
                            vid_sharpen = gr.Slider(0.0, 0.8, value=0.2, step=0.05, label="وضوح وحدّة الوجه")
                            vid_blend = gr.Slider(0.5, 1.0, value=1.0, step=0.05, label="قوة التبديل")
                            vid_gfpgan = gr.Checkbox(
                                value=False,
                                label="تحسين الوجه عبر GFPGAN (يعمل فقط إذا كان ملف الوزن مثبّتًا)",
                            )

                        vid_consent = gr.Checkbox(
                            value=False,
                            label="أؤكد أنني أملك الحق أو الإذن باستخدام هذا الفيديو والصور المرجعية.",
                        )
                        vid_run_btn = gr.Button("🚀 ابدأ تبديل الشخصية في الفيديو", variant="primary")

                    with gr.Column(scale=1):
                        vid_output = gr.Video(label="الفيديو الناتج (مع الصوت الأصلي)")
                        vid_status = gr.Textbox(label="حالة المعالجة", lines=5, interactive=False)
                        vid_preview_img = gr.Image(label="معاينة الشخصيات المكتشفة بالأرقام", type="pil")

                analyze_btn.click(
                    fn=on_analyze_scene,
                    inputs=[vid_input, preview_sec],
                    outputs=[vid_preview_img, vid_status],
                )
                vid_run_btn.click(
                    fn=on_swap_video,
                    inputs=[
                        vid_input,
                        vid_refs,
                        vid_target_mode,
                        vid_face_idx,
                        preview_sec,
                        vid_sim_thresh,
                        vid_start,
                        vid_end,
                        vid_sharpen,
                        vid_blend,
                        vid_gfpgan,
                        vid_consent,
                    ],
                    outputs=[vid_output, vid_status],
                )

            # ---------------------------------------------------------------
            # Tab 2: Quick Still-Image Preview
            # ---------------------------------------------------------------
            with gr.TabItem("🖼️ تجربة سريعة على صورة"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img_target = gr.Image(label="1) صورة المشهد", type="filepath")
                        img_refs = gr.File(
                            label="2) صور مرجعية للشخصية الجديدة (صورة أو أكثر)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        img_target_mode = gr.Radio(
                            choices=list(TARGET_MODE_MAP.keys()),
                            value="الشخصية الرئيسية (الأكبر في المشهد)",
                            label="من الذي تريد تبديله؟",
                        )
                        img_face_idx = gr.Number(value=1, precision=0, minimum=1, label="رقم الشخصية")
                        with gr.Accordion("إعدادات الجودة", open=False):
                            img_sharpen = gr.Slider(0.0, 0.8, value=0.25, step=0.05, label="وضوح وحدّة الوجه")
                            img_blend = gr.Slider(0.5, 1.0, value=1.0, step=0.05, label="قوة التبديل")
                            img_gfpgan = gr.Checkbox(value=False, label="تحسين الوجه عبر GFPGAN")
                        img_consent = gr.Checkbox(
                            value=False,
                            label="أؤكد أنني أملك الحق أو الإذن باستخدام هذه الصور.",
                        )
                        img_run_btn = gr.Button("✨ جرّب التبديل على الصورة", variant="primary")
                    with gr.Column(scale=1):
                        img_output = gr.Image(label="النتيجة", type="pil")
                        img_status = gr.Textbox(label="الحالة", lines=3, interactive=False)

                img_run_btn.click(
                    fn=on_swap_image,
                    inputs=[
                        img_target,
                        img_refs,
                        img_target_mode,
                        img_face_idx,
                        img_sharpen,
                        img_blend,
                        img_gfpgan,
                        img_consent,
                    ],
                    outputs=[img_output, img_status],
                )

            # ---------------------------------------------------------------
            # Tab 3: Experimental Full-Body Character Swap (Wan 2.1 VACE)
            # ---------------------------------------------------------------
            with gr.TabItem("🧍 استبدال الشخصية الكاملة (Wan 2.1 VACE — تجريبي)"):
                gr.HTML(
                    """
                    <div class="note-box">
                        <b>ملاحظة مهمة:</b> هذا الوضع يستبدل <b>كامل الجسم والملابس والوجه</b> باستخدام نموذج <code>Wan 2.1 VACE 1.3B</code>.
                        يتطلب <b>كرت شاشة GPU قوي</b> (مثل Google Colab T4 أو A100) ويعمل أفضل على المقاطع القصيرة (2–4 ثوانٍ).
                        كما يجب تشغيل خلية التثبيت الاختيارية لـ Diffusers في دفتر Colab.
                    </div>
                    """
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        wb_video = gr.Video(label="1) مقطع الفيديو القصير (يفضل 2–4 ثوانٍ)")
                        wb_refs = gr.File(
                            label="2) صور مرجعية للشخصية (1 إلى 3 صور واضحة بخلفية بسيطة)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        wb_prompt = gr.Textbox(
                            label="3) وصف المشهد والشخصية بالإنجليزية (لأفضل نتيجة)",
                            placeholder="Example: The man from the reference image walking in the street, realistic lighting, high detail",
                            lines=2,
                        )
                        with gr.Accordion("إعدادات النموذج", open=True):
                            wb_res = gr.Radio(
                                choices=[
                                    "أفقي 480p (832x480)",
                                    "عمودي ريلز 480p (480x832)",
                                    "مربع سريع (512x512)",
                                ],
                                value="أفقي 480p (832x480)",
                                label="أبعاد الفيديو",
                            )
                            wb_frames = gr.Slider(
                                minimum=17,
                                maximum=81,
                                value=33,
                                step=4,
                                label="عدد الإطارات (33 إطار ≈ ثانيتين عند 16fps)",
                            )
                            wb_steps = gr.Slider(10, 35, value=20, step=1, label="خطوات التوليد (Steps)")
                            wb_cfg = gr.Slider(1.0, 9.0, value=5.0, step=0.5, label="قوة التوجيه (Guidance Scale)")
                            wb_cond = gr.Slider(0.3, 1.5, value=1.0, step=0.05, label="قوة الالتزام بالمشهد")
                            wb_dilate = gr.Slider(4, 32, value=16, step=2, label="توسيع قناع عزل الشخصية (Mask)")
                            wb_seed = gr.Number(value=42, precision=0, label="Seed (لتكرار نفس النتيجة)")

                        wb_consent = gr.Checkbox(
                            value=False,
                            label="أؤكد أنني أملك الحق أو الإذن باستخدام هذا الفيديو والصور المرجعية.",
                        )
                        wb_run_btn = gr.Button("🧪 استبدال الشخصية الكاملة", variant="primary")

                    with gr.Column(scale=1):
                        wb_output = gr.Video(label="الفيديو الناتج")
                        wb_mask_preview = gr.Image(label="معاينة قناع عزل الشخصية (أول إطار)", type="pil")
                        wb_status = gr.Textbox(label="الحالة", lines=4, interactive=False)

                wb_run_btn.click(
                    fn=on_full_body_swap,
                    inputs=[
                        wb_video,
                        wb_refs,
                        wb_prompt,
                        wb_frames,
                        wb_res,
                        wb_steps,
                        wb_cfg,
                        wb_cond,
                        wb_dilate,
                        wb_seed,
                        wb_consent,
                    ],
                    outputs=[wb_output, wb_mask_preview, wb_status],
                )

        gr.Markdown(
            """
            <div class="rtl-note">
            <b>نصائح لأفضل نتيجة من الصور المرجعية:</b>
            <ul>
              <li>ارفع صورتين أو ثلاث صور واضحة للشخصية الجديدة من زوايا قريبة وإضاءة متقاربة مع المشهد — يقوم التطبيق بدمجها تلقائيًا لثبات أعلى.</li>
              <li>لاختيار شخص محدد في فيديو فيه أكثر من شخص: اضبط <i>وقت إطار المعاينة</i>، اضغط <b>تحليل المشهد</b>، ثم اختر رقمه (مثل #2).</li>
              <li>الأوزان الجاهزة لنموذج InsightFace مخصصة للاستخدام غير التجاري/البحثي وفق رخصة InsightFace.</li>
            </ul>
            </div>
            """
        )

    return demo, launch_style_kwargs


def main():
    parser = argparse.ArgumentParser(description="Arabic Video Character Swap Web App")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link (great for Colab)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    demo, launch_style_kwargs = build_ui()
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        **launch_style_kwargs,
    )


if __name__ == "__main__":
    main()
