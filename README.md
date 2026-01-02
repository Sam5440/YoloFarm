# YOLO Demo

YOLO目标检测演示项目，包含模型加载、训练、验证和推理完整流程。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行演示
python yolo_demo.py
```

## 说明

- 首次运行会自动下载YOLOv8n模型和COCO8数据集
- 默认使用CPU训练，如有GPU可修改代码中`device='cpu'`为`device=0`
- 结果保存在`runs/detect/`目录
