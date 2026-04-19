import sys
import os
import requests
import tempfile
import logging
import shutil
from collections import Counter

import cv2
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import PatternFill

# 1. 环境变量屏蔽
# 禁用联网检查，加速启动
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
# 减少 Paddle 自身的调试日志输出
os.environ['GLOG_minloglevel'] = '3'
# 禁用 OneDNN，避免 CPU 模式下 ConvertPirAttribute2RuntimeAttribute 报错
os.environ['FLAGS_use_mkldnn'] = '0'
# 避免 numba 在只读站点包上写缓存时报错
os.environ.setdefault('NUMBA_CACHE_DIR', tempfile.gettempdir())

# 2. 导入依赖
try:
    import paddle
    paddle.set_flags({'FLAGS_use_mkldnn': False})
    from img2table.document import Image
    from img2table.ocr import PaddleOCR as Img2TableOCR
except ImportError as e:
    print(f"[-] 缺少依赖库: {e}")
    sys.exit(1)


def _rgb_to_hex(rgb):
    return ''.join(f"{max(0, min(255, int(v))):02X}" for v in rgb)


def _sample_cell_fill(image_rgb, bbox, padding_ratio=0.06, min_pixels=64):
    x1, y1, x2, y2 = map(int, bbox)
    h, w = image_rgb.shape[:2]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None

    dx = max(1, int((x2 - x1) * padding_ratio))
    dy = max(1, int((y2 - y1) * padding_ratio))
    inner = image_rgb[min(y1 + dy, y2):max(y1 + dy, y2), min(x1 + dx, x2):max(x1 + dx, x2)]
    if inner.size < min_pixels:
        inner = image_rgb[y1:y2, x1:x2]
    if inner.size < min_pixels:
        return None

    pixels = inner.reshape(-1, 3).astype(np.float32)
    if len(pixels) < 8:
        return None

    # 2-cluster quantization: pick the dominant cluster as background.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = Counter(labels.flatten())
    bg_idx = max(counts, key=counts.get)
    bg = centers[bg_idx]

    # Skip near-white backgrounds to avoid painting plain cells.
    if np.linalg.norm(bg - np.array([255, 255, 255], dtype=np.float32)) < 18:
        return None

    # Reject low-signal results where clusters are too similar.
    other_idx = 1 - bg_idx
    if np.linalg.norm(bg - centers[other_idx]) < 12:
        return None

    return tuple(int(round(v)) for v in bg.tolist())


def _apply_fills_from_image(xlsx_path, image_path, tables):
    wb = load_workbook(xlsx_path)
    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"无法读取图片: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    for page_idx, extracted_tables in tables.items():
        for table_idx, table in enumerate(extracted_tables):
            sheet_name = f"Page {page_idx + 1} - Table {table_idx + 1}"
            if sheet_name not in wb.sheetnames:
                continue
            ws = wb[sheet_name]
            for row_idx, row in table.content.items():
                for col_idx, cell in enumerate(row):
                    bbox = cell.bbox
                    bg_rgb = _sample_cell_fill(
                        image_rgb,
                        (bbox.x1, bbox.y1, bbox.x2, bbox.y2)
                    )
                    if bg_rgb is None:
                        continue

                    xl_row = row_idx + 1
                    xl_col = col_idx + 1
                    target = ws.cell(row=xl_row, column=xl_col)
                    target.fill = PatternFill(
                        fill_type='solid',
                        fgColor=_rgb_to_hex(bg_rgb),
                        bgColor=_rgb_to_hex(bg_rgb),
                    )

    wb.save(xlsx_path)


def main():
    if len(sys.argv) != 3:
        print("用法: python img2xls.py <图片URL或本地路径> <输出.xlsx>")
        sys.exit(1)

    input_src, output_dest = sys.argv[1], sys.argv[2]
    temp_file_path = None

    try:
        # 处理输入源
        if input_src.startswith(("http://", "https://")):
            print(f"[*] 正在下载图片: {input_src}")
            response = requests.get(input_src, timeout=15, headers={'User-Agent': 'Mozilla/5.0'})
            response.raise_for_status()
            fd, temp_file_path = tempfile.mkstemp(suffix=".jpg")
            with os.fdopen(fd, 'wb') as f:
                f.write(response.content)
            img_path = temp_file_path
        else:
            img_path = input_src

        print("[*] 正在初始化 Paddle 3.x 引擎...")

        # 3. 使用 img2table 内置的 PaddleOCR 适配层
        # PaddleOCR 3.x 参数：use_textline_orientation 替代旧的 use_angle_cls
        # 如需 GPU 加速，可通过 kw 传递 device 参数
        ocr = Img2TableOCR(
            lang="ch",
            kw={"use_textline_orientation": True}
        ) 

        print("[*] 正在分析表格并导出 Excel...")
        doc = Image(img_path)

        # 先导出基础表格，再回填文字背景色
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_xlsx:
            tmp_xlsx_path = tmp_xlsx.name

        try:
            doc.to_xlsx(dest=tmp_xlsx_path, ocr=ocr)
            extracted = doc.extract_tables(ocr=ocr)
            extracted = {0: extracted} if isinstance(extracted, list) else extracted
            _apply_fills_from_image(tmp_xlsx_path, img_path, extracted)
            shutil.move(tmp_xlsx_path, output_dest)
        finally:
            if os.path.exists(tmp_xlsx_path):
                os.remove(tmp_xlsx_path)
        
        print(f"[+] ✅ 转换成功！结果已保存至: {output_dest}")

    except Exception as e:
        print(f"[-] ❌ 执行失败: {e}")
        
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    main()
