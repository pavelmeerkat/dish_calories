import os
import random
from functools import partial

import numpy as np

import timm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

import torchmetrics

from transformers import AutoModel, AutoTokenizer

from scripts.dataset import DishDataset, TransformDataset, collate_fn, get_transforms


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = True


def set_requires_grad(module: nn.Module, unfreeze_pattern="", verbose=False):
    if len(unfreeze_pattern) == 0:
        for _, param in module.named_parameters():
            param.requires_grad = False
        return

    pattern = unfreeze_pattern.split("|")

    for name, param in module.named_parameters():
        if any([name.startswith(p) for p in pattern]):
            param.requires_grad = True
            if verbose:
                print(f"Разморожен слой: {name}")
        else:
            param.requires_grad = False


class DishModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.text_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)
        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0
        )

        self.text_proj = nn.Linear(self.text_model.config.hidden_size, config.HIDDEN_DIM)
        self.image_proj = nn.Linear(self.image_model.num_features, config.HIDDEN_DIM)

        self.mass_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, config.HIDDEN_DIM // 4),
            nn.ReLU()
        )

        combined_dim = config.HIDDEN_DIM + config.HIDDEN_DIM + (config.HIDDEN_DIM // 4)
        
        self.regressor = nn.Sequential(
            nn.Linear(combined_dim, config.HIDDEN_DIM // 2),
            nn.LayerNorm(config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(config.HIDDEN_DIM // 2, config.NUM_CLASSES)
        )

    def forward(self, input_ids, attention_mask, image, total_mass):
        text_features = self.text_model(input_ids, attention_mask).last_hidden_state[:, 0, :]
        image_features = self.image_model(image)

        text_emb = self.text_proj(text_features)
        image_emb = self.image_proj(image_features)

        mass_emb = self.mass_proj(total_mass.unsqueeze(1))

        fused_emb = torch.cat([text_emb, image_emb, mass_emb], dim=1)
        prediction = self.regressor(fused_emb)
        return prediction
    

def train(config, device):
    seed_everything(config.SEED)
    
    model = DishModel(config).to(device)

    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
    
    set_requires_grad(model.text_model,
                      unfreeze_pattern=config.TEXT_MODEL_UNFREEZE, verbose=True)
    set_requires_grad(model.image_model,
                      unfreeze_pattern=config.IMAGE_MODEL_UNFREEZE, verbose=True)
    
    optimizer = AdamW([{
        'params': model.text_model.parameters(),
        'lr': config.TEXT_LR
    }, {
        'params': model.image_model.parameters(),
        'lr': config.IMAGE_LR
    }, {
        'params': model.regressor.parameters(),
        'lr': config.CLASSIFIER_LR
    }])
    
    criterion = nn.L1Loss()
    
    transforms = get_transforms(config)
    val_transforms = get_transforms(config, ds_type="test")
    
    dataset = DishDataset(config, transforms, split='train')
    train_dataset, val_dataset = random_split(dataset, [0.8, 0.2])

    train_dataset = TransformDataset(train_dataset, transforms)
    val_dataset = TransformDataset(val_dataset, val_transforms)
    
    train_loader = DataLoader(train_dataset,
                              batch_size=config.BATCH_SIZE,
                              shuffle=True,
                              collate_fn=partial(collate_fn,
                                                 tokenizer=tokenizer))
    val_loader = DataLoader(val_dataset,
                            batch_size=config.BATCH_SIZE,
                            shuffle=False,
                            collate_fn=partial(collate_fn,
                                               tokenizer=tokenizer))
    
    mae_metric_train = torchmetrics.MeanAbsoluteError().to(device)
    mae_metric_val = torchmetrics.MeanAbsoluteError().to(device)
    
    best_mae_val = float('inf')
    
    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0
        
        for batch in tqdm(train_loader):
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'total_mass': batch['total_mass'].to(device).float()
            }
            
            labels = batch['total_calories'].to(device).float()
            
            optimizer.zero_grad()
            predictions = model(**inputs).squeeze()
            
            loss = criterion(predictions, labels)
        
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            mae_metric_train.update(preds=predictions, target=labels)
        
        train_mae = mae_metric_train.compute().cpu().item()
        val_mae = validate(model, val_loader, device, mae_metric_val)
        mae_metric_val.reset()
        mae_metric_train.reset()
        
        print(
            f"Epoch {epoch}/{config.EPOCHS-1} | avg_Loss: {total_loss/len(train_loader):.4f} | "
            f"Train MAE: {train_mae:.4f} | Val MAE: {val_mae:.4f}"
        )
        
        if val_mae < best_mae_val:
            print(f"New best model, epoch: {epoch}")
            best_mae_val = val_mae
            torch.save(model.state_dict(), config.SAVE_PATH)

        if val_mae < config.DESIRED_MAE:
            print("Достигнута целевая MAE на валидации, остановка обучения.")
            break


def validate(model, val_loader, device, metric):
    model.eval()
    
    with torch.no_grad():
        for batch in val_loader:
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'total_mass': batch['total_mass'].to(device).float()
            }
            labels = batch['total_calories'].to(device).float()
            predictions = model(**inputs).squeeze()
            metric.update(preds=predictions, target=labels)
    
    return  metric.compute().cpu().item()


def eval(config, device):
    seed_everything(config.SEED)

    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
    test_transforms = get_transforms(config, ds_type="test")
    
    test_dataset = DishDataset(config, test_transforms, split='test')
    test_loader = DataLoader(test_dataset,
                        batch_size=config.BATCH_SIZE,
                        shuffle=False,
                        collate_fn=partial(collate_fn,
                                            tokenizer=tokenizer))

    model = DishModel(config)
    model.load_state_dict(torch.load(config.SAVE_PATH))
    model.to(device)
    mae_metric = torchmetrics.MeanAbsoluteError().to(device)
    
    model.eval()
    
    errors = []
    images = []
    texts = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'total_mass': batch['total_mass'].to(device).float()
            }
            labels = batch['total_calories'].to(device).float()
            predictions = model(**inputs).squeeze()
            mae_metric.update(preds=predictions, target=labels)
            
            batch_errors = torch.abs(predictions - labels)
            for i in range(len(batch_errors)):
                errors.append({
                    'error': batch_errors[i].item(),
                    'pred': predictions[i].item(),
                    'true': labels[i].item(),
                    'image_idx': batch_idx * config.BATCH_SIZE + i
                })
                images.append(batch['image'][i].cpu())
                texts.append(tokenizer.decode(batch['input_ids'][i], skip_special_tokens=True))
    
    errors.sort(key=lambda x: x['error'], reverse=True)
    top_errors = errors[:15]
    
    print("Топ-5 самых тяжёлых примеров:")
    for i, err in enumerate(top_errors, 1):
        idx = err['image_idx']
        img = images[idx]
        text = texts[idx][:100]
        
        img_display = img.permute(1, 2, 0)
        img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())
        
        plt.figure(figsize=(6, 6))
        plt.imshow(img_display)
        plt.title(f"Ошибка: {err['error']:.2f}\nПредсказано: {err['pred']:.2f}, Истинно: {err['true']:.2f}\n{text}")
        plt.axis('off')
        plt.show()
    
    return mae_metric.compute().cpu().item()