from ultralytics import YOLO
import torch

if __name__ == '__main__':
    # 检测设备
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {'GPU' if device == 0 else 'CPU'}")

    # 1. 模型加载
    print("=== 1. 加载YOLO模型 ===")
    model = YOLO('yolov8s.pt')  # 加载预训练的YOLOv8 nano模型
    print("模型加载成功！")

    # 2. 数据训练
    print("\n=== 2. 训练模型 ===")
    results = model.train(
        data='coco8.yaml',  # 使用COCO8示例数据集
        epochs=3,           # 训练3个epoch（演示用）
        imgsz=640,          # 图像大小
        batch=8,            # 批次大小
        device=device
    )
    print("训练完成！")

    # 3. 模型验证
    print("\n=== 3. 验证模型 ===")
    metrics = model.val(device=device)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    # 4. 推理演示
    print("\n=== 4. 推理演示 ===")
    results = model.predict(source='https://ultralytics.com/images/bus.jpg', save=True, device=device)
    results = model.predict(source='1.jpg', save=True, device=device)
    results = model.predict(source='2.jpg', save=True, device=device)

    print(f"检测结果已保存到: {results[0].save_dir}")
    print("演示完成！")
