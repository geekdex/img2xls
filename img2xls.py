import sys
import os
import requests
import tempfile
import logging

# 1. 环境变量屏蔽
# 禁用联网检查，加速启动
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
# 减少 Paddle 自身的调试日志输出
os.environ['GLOG_minloglevel'] = '3'
# 禁用 OneDNN，避免 CPU 模式下 ConvertPirAttribute2RuntimeAttribute 报错
os.environ['FLAGS_use_mkldnn'] = '0'

# 2. 导入依赖
try:
    import paddle
    paddle.set_flags({'FLAGS_use_mkldnn': False})
    from img2table.document import Image
    from img2table.ocr import PaddleOCR as Img2TableOCR
except ImportError as e:
    print(f"[-] 缺少依赖库: {e}")
    sys.exit(1)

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
        
        # 导出结果
        # 如果是无边框表格，可以尝试加参数：borderless_tables=True
        doc.to_xlsx(dest=output_dest, ocr=ocr)
        
        print(f"[+] ✅ 转换成功！结果已保存至: {output_dest}")

    except Exception as e:
        print(f"[-] ❌ 执行失败: {e}")
        
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    main()
