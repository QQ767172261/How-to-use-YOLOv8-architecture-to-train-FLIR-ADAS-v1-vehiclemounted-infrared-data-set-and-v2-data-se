为了使用YOLOv8架构训练FLIR ADAS v1和v2数据集，我们需要遵循几个关键步骤：数据准备、配置文件设置、模型训练、优化以及推理与可视化。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cc509a438a224755a342b76db9ed2935.png)


车载红外数据集FLIR ADAS v1和FLIR ADAS v2 ，其中v1训练集8862张，v2训练集10742张，yolo格式。v1类别有3类:person bicycle car，![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e801595b9a314b1b92f29280abbdaa45.png)


v2类别有16类:0: person 1: bike 2: car 3: motor 4: bus 5: train 6: truck 7: light 8: hydrant 9: sign 10: dog 11: deer 12: skateboard 13: stroller 14: scooter 15: other vehicle。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/830881b861014546b57ed80620b0f830.png)

### 数据预处理

假设你的数据已经转换为YOLO格式（即图像和对应的`.txt`标签文件），确保它们按照以下结构组织：

```
flir_dataset/
├── flir_v1/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── flir_v2/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
data_flir.yaml
```

`data_flir.yaml` 文件示例：

```yaml
train: [./flir_dataset/flir_v1/images/train, ./flir_dataset/flir_v2/images/train]
val: [./flir_dataset/flir_v1/images/val, ./flir_dataset/flir_v2/images/val]

nc: 16  # 类别数量（取两个数据集中最大的类别数）
names: ['person', 'bike', 'car', 'motor', 'bus', 'train', 'truck', 'light', 'hydrant', 'sign', 'dog', 'deer', 'skateboard', 'stroller', 'scooter', 'other vehicle']
```

### 安装依赖项

确保安装了必要的库：

```bash
pip install ultralytics pillow opencv-python-headless tensorboard
```

### 训练模型

编写Python脚本开始训练过程：

```python
from ultralytics import YOLO
import yaml

def main_train():
    # 加载YOLOv8模型
    model = YOLO('yolov8n.yaml')  # 或者直接加载预训练权重
    
    with open('./data_flir.yaml', 'r') as file:
        data_yaml = yaml.safe_load(file)

    results = model.train(
        data=data_yaml,
        epochs=100,  # 根据需要调整
        imgsz=640,
        batch=16,
        project='./runs/detect',
        name='flir_object_detection',
        optimizer='SGD',
        device='0',  # 使用GPU编号
        save=True,
        cache=True,
    )

if __name__ == '__main__':
    main_train()
```

### 模型优化

- **学习率调整**：尝试不同的学习率策略。
- **增加训练轮次**：根据实际情况增加或减少训练轮次。
- **数据增强**：利用更多的数据增强技术来扩充数据集。

### 可视化界面

使用TensorBoard监控训练过程：

```bash
tensorboard --logdir runs/
```

然后在浏览器中访问`http://localhost:6006`查看训练进度和结果。

### 推理与结果可视化

编写推理脚本进行预测并可视化结果：

```python
import cv2
from PIL import Image
from ultralytics import YOLO

model = YOLO('./runs/detect/flir_object_detection/weights/best.pt')

def detect_objects(image_path):
    results = model.predict(source=image_path)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.numpy()
        for box in boxes:
            r = box.xyxy
            x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            label = result.names[int(box.cls)]
            confidence = box.conf
            if confidence > 0.5:  # 设置置信度阈值
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绘制矩形框
                cv2.putText(img, f'{label} {confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return img

# 示例调用
result_image = detect_objects('your_test_image.png')  # 确保测试图像路径正确
Image.fromarray(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)).show()  # 使用PIL显示图像
```

使用YOLOv8架构训练FLIR ADAS v1和v2数据集，实现目标检测任务。
