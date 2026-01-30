class Config:
    # для воспроизводимости
    SEED = 42

    # Модели
    TEXT_MODEL_NAME = "distilbert-base-uncased"
    IMAGE_MODEL_NAME = "tf_efficientnet_b0"

    # Какие слои размораживаем - совпадают с нэймингом в моделях
    TEXT_MODEL_UNFREEZE = "transformer.layer.5"
    IMAGE_MODEL_UNFREEZE = "blocks.6|conv_head|bn2"

    # Гиперпараметры
    BATCH_SIZE = 64 
    TEXT_LR = 3e-5
    IMAGE_LR = 1e-4
    CLASSIFIER_LR = 1e-3
    EPOCHS = 150
    DROPOUT = 0.3
    HIDDEN_DIM = 512
    NUM_CLASSES = 1

    # Пути
    DISH_DF_PATH = "data/dish.csv"
    INGREDIENTS_DF_PATH = "data/ingredients.csv"
    SAVE_PATH = "data/best_model.pth"

    # Целевая MAE для остановки обучения
    DESIRED_MAE = 50.0