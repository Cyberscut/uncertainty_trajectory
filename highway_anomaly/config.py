import os


class Config:
    # 路径设置
    TRAIN_FILE = 'data/train_data.txt'
    TEST_FILE = 'data/test_data.txt'
    CHECKPOINT_DIR = 'checkpoints'
    MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'transformer_ae.pth')
    SCALER_PATH = os.path.join(CHECKPOINT_DIR, 'scaler.pkl')

    # 数据处理参数
    SEQ_LEN = 20  # 窗口长度
    STRIDE = 5  # 滑动步长

    # === 修改点: 输入维度改为 8 ===
    # [norm_dx, norm_dy, speed, accel, sin, cos, aspect_ratio, area_change]
    INPUT_DIM = 8

    # 模型参数
    D_MODEL = 64
    NHEAD = 4
    NUM_ENCODER_LAYERS = 3
    DIM_FEEDFORWARD = 128
    DROPOUT = 0.1

    # 训练参数
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    EPOCHS = 1000  # 稍微加一点轮数，因为特征变多了
    DEVICE = 'cuda'