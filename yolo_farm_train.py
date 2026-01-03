from ultralytics import YOLO
import torch

if __name__ == '__main__':
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {'GPU' if device == 0 else 'CPU'}")

    print("=== 加载YOLO分类模型 ===")
    model = YOLO('yolo11n-cls.pt')
    print("模型加载成功！")

    print("\n=== 训练模型 ===")
    results = model.train(
        data='raw_data/rice leaves.v1i.folder',
        epochs=50,
        imgsz=224,
        batch=16,
        device=device,
        project='runs/classify',
        name='rice_disease'
    )
    print("训练完成！")

    print("\n=== 验证模型 ===")
    metrics = model.val(device=device)
    print(f"Top1准确率: {metrics.top1:.4f}")
    print(f"Top5准确率: {metrics.top5:.4f}")

    print("\n训练结果已保存到: runs/classify/rice_disease")
