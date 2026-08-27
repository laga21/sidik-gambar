import os
import json
import re
import cv2
import gc
import numpy as np
import datetime
import gradio as gr
import torch
from PIL import Image, ImageChops, ImageEnhance
from transformers import AutoImageProcessor, AutoModelForImageClassification
from google import genai
from google.genai import types

# Pustaka ReportLab untuk membuat dokumen PDF
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

# ==================== KONFIGURASI APLIKASI ====================
APP_NAME = "SidikGambar v.00.01"

env_keys = os.environ.get("GEMINI_API_KEYS", "")
GEMINI_API_KEYS = [k.strip() for k in env_keys.split(",") if k.strip()]

PRIMARY_MODEL = "gemini-3.6-flash"

REPO_MODEL_1 = "organika/sdxl-detector"
REPO_MODEL_2 = "dima806/deepfake_vs_real_image_detection"
REPO_MODEL_3 = "umm-maybe/AI-image-detector"

LOCAL_DIR_1 = "./models/sdxl-detector"
LOCAL_DIR_2 = "./models/deepfake-detector"
LOCAL_DIR_3 = "./models/vit-ai-detector"

def load_or_download_model(repo_id, local_path):
    if os.path.exists(local_path) and os.listdir(local_path):
        processor = AutoImageProcessor.from_pretrained(local_path, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(local_path, local_files_only=True)
    else:
        processor = AutoImageProcessor.from_pretrained(repo_id)
        model = AutoModelForImageClassification.from_pretrained(repo_id)
        processor.save_pretrained(local_path)
        model.save_pretrained(local_path)
    return processor, model.eval()

print(f"Memuat 3 Model Lokal Ensemble di Server...")
proc1, model1 = load_or_download_model(REPO_MODEL_1, LOCAL_DIR_1)
proc2, model2 = load_or_download_model(REPO_MODEL_2, LOCAL_DIR_2)
proc3, model3 = load_or_download_model(REPO_MODEL_3, LOCAL_DIR_3)

# ==================== SKEMA MANAJEMEN MEMORI ====================

def clear_memory():
    """Membersihkan cache memori PyTorch dan memanggil Garbage Collection."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

# ==================== HELPER FORMATTING ====================

def markdown_to_reportlab_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*(.*?)\*', r'<i>\1</i>', text)
    text = text.replace('\n', '<br/>')
    return text

# ==================== MODUL DETEKSI & ANALYSIS ====================

def calculate_ela(image: Image.Image, quality=90):
    temp_filename = "temp_ela.jpg"
    try:
        image.convert("RGB").save(temp_filename, 'JPEG', quality=quality)
        saved_image = Image.open(temp_filename)
        
        ela_image = ImageChops.difference(image.convert("RGB"), saved_image)
        extrema = ela_image.getextrema()
        max_diff = max([ex[1] for ex in extrema]) or 1
        scale = 255.0 / max_diff
        ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
        
        ela_array = np.array(ela_image)
        ela_score = float(np.mean(ela_array))
        
        return ela_score, ela_image
    except Exception:
        return 0.0, None
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        clear_memory()

def crop_key_regions(image: Image.Image):
    w, h = image.size
    cropped = image.crop((int(w * 0.4), 0, w, int(h * 0.7)))
    return cropped

def get_single_model_prob(model, processor, img):
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    labels = [str(l).lower() for l in model.config.id2label.values()]
    ai_idx = next((i for i, l in enumerate(labels) if any(k in l for k in ['artific', 'ai', 'fake', 'synthetic'])), 1)
    
    # Bebaskan tensor dari memori lokal fungsi
    del inputs, outputs
    clear_memory()
    return float(probs[ai_idx])

def generate_local_engine_analysis(ela_score, local_ai_score, score_m1, score_m2, score_m3):
    analysis = []
    
    if ela_score > 35.0:
        analysis.append(f"• <b>Anomali Kompresi Piksel (ELA {ela_score:.1f}):</b> Ditemukan ketidakseragaman kompresi JPEG yang signifikan, mengindikasikan manipulasi/aset AI komposit.")
    else:
        analysis.append(f"• <b>Kerapian Kompresi Piksel (ELA {ela_score:.1f}):</b> Tingkat deviasi kompresi relatif stabil dalam batas wajar.")
        
    analysis.append(f"• <b>SDXL Detector:</b> {score_m1*100:.1f}% AI | <b>Deepfake Detector:</b> {score_m2*100:.1f}% AI | <b>ViT AI Detector:</b> {score_m3*100:.1f}% AI")

    if local_ai_score > 0.60:
        analysis.append(f"• <b>Pola Frekuensi & Fitur Spasial ({local_ai_score*100:.1f}% AI Ensemble):</b> Terdapat kesepakatan mayoritas model lokal terhadap mikropola piksel buatan AI/Diffusion.")
    elif local_ai_score > 0.35:
        analysis.append(f"• <b>Pola Frekuensi Spasial ({local_ai_score*100:.1f}% AI Ensemble):</b> Gambar menunjukkan karakteristik campuran antara desain vektor manual dan render sintetis.")
    else:
        analysis.append(f"• <b>Pola Frekuensi Spasial ({local_ai_score*100:.1f}% AI Ensemble):</b> Struktur piksel dominan menunjukkan sifat fotografi alami atau tata letak grafik manusia.")

    overall_score = (ela_score / 50.0 * 0.3) + (local_ai_score * 0.7)
    if overall_score > 0.5:
        kesimpulan = "<b>Kesimpulan Engine Lokal:</b> Terindikasi kuat sebagai <b>AI Generated / Komposit Digital</b> berdasarkan analisis piksel 3 model."
    else:
        kesimpulan = "<b>Kesimpulan Engine Lokal:</b> Cenderung berupa <b>Karya Manusia / Foto Fisik</b> dengan indikasi AI yang rendah."

    return "\n".join(analysis) + "\n\n" + kesimpulan

def analyze_gemini_with_fallback(image: Image.Image, cropped_obj: Image.Image):
    prompt = (
        f"Bertindaklah sebagai Sistem Detektor AI Forensik untuk {APP_NAME}.\n"
        "PERATURAN AUDIT:\n"
        "1. Objek Render 3D/Stock Asset (seperti mikrofon krom, piala emas, karakter 3D) tanpa derau foto fisik adalah BUKTI KUAT (>90%) buatan AI.\n"
        "2. Gambar Komposit: Jika aset visual utamanya buatan AI, kategorikan SELURUH gambar ini sebagai AI Generated/Fake.\n"
        "3. Abaikan kerapian teks/logo resmi sebagai bukti manusia.\n\n"
        "Berikan skor estimasi probabilitas AI (0.0 = 100% Manusia, 1.0 = 100% AI/Fake).\n"
        "Jawab HANYA dalam format JSON:\n"
        "{\n"
        '  "ai_score": 0.95,\n'
        '  "alasan_utama": "Analisis mendalam 3-4 kalimat mengapa gambar terindikasi AI/Fake..."\n'
        "}"
    )
    
    if not GEMINI_API_KEYS:
        return None, "(Offline Mode) GEMINI_API_KEYS belum dikonfigurasi di Environment Variable server."

    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json"
    )

    for idx, api_key in enumerate(GEMINI_API_KEYS, start=1):
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=PRIMARY_MODEL,
                contents=[image, cropped_obj, prompt],
                config=gen_config
            )
            cleaned_text = re.sub(r'```json\s*|\s*```', '', response.text).strip()
            data = json.loads(cleaned_text)
            alasan = data.get("alasan_utama", response.text)
            return float(data.get("ai_score", 0.5)), f"[{PRIMARY_MODEL}] {alasan}"
        except Exception:
            continue
                    
    return None, "(Offline Mode) Layanan Gemini API sedang tidak dapat diakses (Limit Kuota RPD tercapai)."

# ==================== MODUL EXPORT PDF PROFESSIONAL ====================

def generate_pdf_report(image_path, file_name, timestamp_str, final_status, final_ai_pct, ela_score, gemini_score_pct, local_score_pct, local_analysis, gemini_analysis):
    pdf_filename = f"Laporan_Forensik_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf_path = os.path.join(os.getcwd(), pdf_filename)
    
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36
    )
    
    styles = getSampleStyleSheet()
    primary_color = colors.HexColor("#1A365D")
    bg_light = colors.HexColor("#EDF2F7")
    
    style_header = ParagraphStyle('HeaderTitle', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=20, textColor=colors.white)
    style_sub_header = ParagraphStyle('HeaderSub', parent=styles['Normal'], fontName='Helvetica', fontSize=10, textColor=colors.HexColor("#E2E8F0"))
    style_title = ParagraphStyle('SectionTitle', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=12, textColor=primary_color, spaceAfter=6)
    style_body = ParagraphStyle('BodyText', parent=styles['Normal'], fontName='Helvetica', fontSize=9, leading=13, textColor=colors.HexColor("#2D3748"))

    story = []
    
    header_data = [
        [Paragraph(f"<b>{APP_NAME}</b>", style_header)],
        [Paragraph("SISTEM DETEKSI & AUDIT FORENSIK GAMBAR DIGITAL", style_sub_header)]
    ]
    header_table = Table(header_data, colWidths=[540])
    header_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), primary_color),
        ('TOPPADDING', (0,0), (-1,-1), 12),
        ('BOTTOMPADDING', (0,0), (-1,-1), 12),
        ('LEFTPADDING', (0,0), (-1,-1), 15),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 15))
    
    temp_preview = "temp_pdf_preview.jpg"
    try:
        img_pil = Image.open(image_path)
        img_pil.thumbnail((200, 200))
        img_pil.save(temp_preview)
        
        gemini_str_val = f"{gemini_score_pct:.1f}% AI" if gemini_score_pct is not None else "N/A (Offline)"
        
        meta_text = (
            f"<b>Nama Berkas:</b> {file_name}<br/>"
            f"<b>Waktu Pemrosesan:</b> {timestamp_str}<br/>"
            f"<b>Metode Analisis:</b> Multi-Engine Ensemble (3 Model Lokal + Gemini AI)<br/>"
            f"<b>Status Klasifikasi:</b> {final_status}<br/>"
            f"<b>Tingkat Kepercayaan AI (Kombinasi):</b> {final_ai_pct:.1f}%"
        )
        
        meta_table_data = [
            [RLImage(temp_preview, width=180, height=180), Paragraph(meta_text, style_body)]
        ]
        meta_table = Table(meta_table_data, colWidths=[200, 340])
        meta_table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BACKGROUND', (0,0), (-1,-1), bg_light),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E0")),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
            ('TOPPADDING', (0,0), (-1,-1), 10),
            ('BOTTOMPADDING', (0,0), (-1,-1), 10),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 15))
        
        story.append(Paragraph("INDIKATOR DUKUNGAN TEKNIS MULTI-ENGINE", style_title))
        story.append(HRFlowable(width="100%", thickness=1, color=primary_color, spaceAfter=8))
        
        tech_data = [
            ["Parameter Forensik", "Nilai Terukur", "Keterangan Integrasi Engine"],
            ["Error Level Analysis (ELA)", f"{ela_score:.1f}", "Skor > 30 mengindikasikan anomali kompresi/manipulasi piksel."],
            ["Ensemble 3 Model Lokal", f"{local_score_pct:.1f}% AI", "Kombinasi ViT, SDXL Detector, & Deepfake Detector."],
            ["Gemini Multimodal Forensics", gemini_str_val, "Pemeriksaan logika semantik, tekstur 3D, dan anatomi visual."]
        ]
        tech_table = Table(tech_data, colWidths=[160, 100, 280])
        tech_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), primary_color),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 8.5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, bg_light]),
        ]))
        story.append(tech_table)
        story.append(Spacer(1, 15))
        
        story.append(Paragraph("1. AUDIT FORENSIK ENGINE LOKAL (ENSEMBLE 3 MODEL)", style_title))
        story.append(HRFlowable(width="100%", thickness=1, color=primary_color, spaceAfter=8))
        story.append(Paragraph(markdown_to_reportlab_html(local_analysis), style_body))
        story.append(Spacer(1, 15))

        story.append(Paragraph("2. AUDIT SEMANTIK & VISUAL (GEMINI MULTIMODAL API)", style_title))
        story.append(HRFlowable(width="100%", thickness=1, color=primary_color, spaceAfter=8))
        story.append(Paragraph(markdown_to_reportlab_html(gemini_analysis), style_body))
        story.append(Spacer(1, 20))
        
        footer_text = f"Dokumen ini dibuat secara otomatis oleh {APP_NAME} pada {timestamp_str}."
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#A0AEC0"), spaceAfter=5))
        story.append(Paragraph(footer_text, ParagraphStyle('Footer', parent=styles['Normal'], fontName='Helvetica-Oblique', fontSize=8, textColor=colors.HexColor("#718096"), alignment=1)))
        
        doc.build(story)
    finally:
        if os.path.exists(temp_preview):
            os.remove(temp_preview)
        clear_memory()
        
    return pdf_path

# ==================== MAIN PIPELINE ====================

def predict_and_generate_report(image_file):
    if image_file is None:
        return None, "Silakan unggah gambar terlebih dahulu.", "", None
    
    file_path = image_file.name if hasattr(image_file, 'name') else image_file
    file_name = os.path.basename(file_path)
    timestamp_str = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S WIB")
    
    image = Image.open(file_path)
    
    try:
        ela_score, _ = calculate_ela(image)
        cropped_element = crop_key_regions(image)
        
        img_flipped = image.transpose(Image.FLIP_LEFT_RIGHT)
        score_m1 = (get_single_model_prob(model1, proc1, image) + get_single_model_prob(model1, proc1, img_flipped)) / 2.0
        score_m2 = (get_single_model_prob(model2, proc2, image) + get_single_model_prob(model2, proc2, img_flipped)) / 2.0
        score_m3 = (get_single_model_prob(model3, proc3, image) + get_single_model_prob(model3, proc3, img_flipped)) / 2.0
        
        local_ai_score = (score_m1 + score_m2 + score_m3) / 3.0
        local_analysis_text = generate_local_engine_analysis(ela_score, local_ai_score, score_m1, score_m2, score_m3)
        
        gemini_ai_score, gemini_reason = analyze_gemini_with_fallback(image, cropped_element)
        
        if gemini_ai_score is not None:
            if ela_score > 35.0 or gemini_ai_score > 0.80:
                final_ai_score = max(gemini_ai_score, 0.90)
            else:
                final_ai_score = (gemini_ai_score * 0.75) + (local_ai_score * 0.25)
            gemini_pct_val = gemini_ai_score * 100
        else:
            if ela_score > 35.0:
                final_ai_score = max(local_ai_score, 0.85)
            else:
                final_ai_score = local_ai_score
            gemini_pct_val = None
            
        final_human_score = 1.0 - final_ai_score
        final_ai_pct = final_ai_score * 100
        final_status = "AI Generated / Synthetic" if final_ai_pct > 50 else "Human / Real Photo"
        
        final_scores = {
            "AI Generated / Artificial": final_ai_score,
            "Human / Real Photo": final_human_score,
        }
        
        laporan_lokal_box = (
            f"🖥️ --- ANALISIS ENGINE LOKAL (ENSEMBLE 3 MODEL) ---\n"
            f"• Error Level Analysis (ELA) : {ela_score:.1f}\n"
            f"• Rata-Rata Ensemble Lokal   : {local_ai_score*100:.1f}% AI\n\n"
            f"{local_analysis_text}"
        )
        
        laporan_gemini_box = (
            f"🌐 --- ANALISIS GEMINI MULTIMODAL API ---\n"
            f"{gemini_reason}"
        )
        
        pdf_path = generate_pdf_report(
            image_path=file_path,
            file_name=file_name,
            timestamp_str=timestamp_str,
            final_status=final_status,
            final_ai_pct=final_ai_pct,
            ela_score=ela_score,
            gemini_score_pct=gemini_pct_val,
            local_score_pct=local_ai_score * 100,
            local_analysis=local_analysis_text,
            gemini_analysis=gemini_reason
        )
        
        return final_scores, laporan_lokal_box, laporan_gemini_box, pdf_path
        
    finally:
        # Menutup file objek gambar PIL dan menjalankan pembersihan total RAM
        image.close()
        clear_memory()

# ==================== GRADIO INTERFACE ====================

port = int(os.environ.get("PORT", 7860))

demo = gr.Interface(
    fn=predict_and_generate_report,
    inputs=gr.Image(type="filepath", label="Unggah Gambar untuk Diperiksa"),
    outputs=[
        gr.Label(num_top_classes=2, label="Hasil Klasifikasi Kombinasi"),
        gr.Textbox(label="1. Analisis Forensik Lokal (Ensemble 3 Model)", lines=8),
        gr.Textbox(label="2. Analisis Visual Semantik (Gemini API)", lines=8),
        gr.File(label="Unduh Laporan PDF Resmi")
    ],
    title=f"Aplikasi Deteksi AI: {APP_NAME}",
    description=f"Sistem inspeksi digital {APP_NAME} dengan modul Ensemble 3 Model Lokal (ViT, SDXL, Deepfake) & Gemini AI.",
    flagging_mode="never"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=port)