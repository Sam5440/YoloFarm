import torch

# 验证CUDA是否可用
print("CUDA是否可用：", torch.cuda.is_available())
# 验证可用CUDA设备数量
print("可用CUDA设备数量：", torch.cuda.device_count())
# 验证当前CUDA设备名称
if torch.cuda.is_available():
    print("当前CUDA设备：", torch.cuda.get_device_name(0))