import torch
from torch.utils.data import Dataset
from PIL import Image

import timm
import pandas as pd
import numpy as np

import albumentations as A


class DishDataset(Dataset):
    def __init__(self, config, transforms, split='train'):
        df = pd.read_csv(config.DISH_DF_PATH)
        self.df = df[df['split'] == split].reset_index(drop=True)

        ingredients_df = pd.read_csv(config.INGREDIENTS_DF_PATH)
        self.ingredient_map = dict(zip(ingredients_df['id'], ingredients_df['ingr']))

        self.transforms = transforms

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        total_calories = self.df.loc[idx, "total_calories"]
        total_mass = self.df.loc[idx, "total_mass"]
        img_path = self.df.loc[idx, "dish_id"]

        ingredients_ids = self.df.loc[idx, "ingredients"]
        ingredients = self._get_ingredient_names(ingredients_ids)

        image = Image.open(f"data/images/{img_path}/rgb.png").convert('RGB')
        image = self.transforms(image=np.array(image))["image"]

        return {
            "total_calories": total_calories,
            "total_mass": total_mass,
            "ingredients": ingredients,
            "image": image
        }
    
    def _get_ingredient_names(self, ingredients_ids):
        ingredient_parts = ingredients_ids.split(';')
        ingredient_names = []
        
        for part in ingredient_parts:
            if part:
                if '_' in part:
                    id_part = part.split('_')[-1]
                    ingredient_id = int(id_part) if id_part.isdigit() else id_part
                    ingredient_names.append(self.ingredient_map[ingredient_id])
        return " ".join(ingredient_names)
    

class TransformDataset(Dataset):
    def __init__(self, dataset, transforms):
        super(TransformDataset, self).__init__()
        self.dataset = dataset
        self.transforms = transforms

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
    

def collate_fn(batch, tokenizer):
    ingredients = [item["ingredients"] for item in batch]
    images = torch.stack([item["image"] for item in batch])
    total_calories = torch.FloatTensor([item["total_calories"] for item in batch])
    total_mass = torch.FloatTensor([item["total_mass"] for item in batch])

    tokenized_input = tokenizer(ingredients,
                                return_tensors="pt",
                                padding="max_length",
                                truncation=True)

    return {
        "total_calories": total_calories,
        "total_mass": total_mass,
        "image": images,
        "input_ids": tokenized_input["input_ids"],
        "attention_mask": tokenized_input["attention_mask"]
    }
    

def get_transforms(config, ds_type="train"):
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
    
    if ds_type == "train":
        transforms = A.Compose(
            [
                A.SmallestMaxSize(
                    max_size=max(cfg.input_size[1], cfg.input_size[2]), p=1.0),
                A.RandomCrop(
                    height=cfg.input_size[1], width=cfg.input_size[2], p=1.0),
                A.Affine(scale=(0.8, 1.2),
                         rotate=(-15, 15),
                         translate_percent=(-0.1, 0.1),
                         shear=(-10, 10),
                         fill=0,
                         p=0.8),
                A.CoarseDropout(
                    num_holes_range=(2, 8),
                    hole_height_range=(int(0.07 * cfg.input_size[1]),
                                       int(0.15 * cfg.input_size[1])),
                    hole_width_range=(int(0.1 * cfg.input_size[2]),
                                      int(0.15 * cfg.input_size[2])),
                    fill=0,
                    p=0.5),
                A.ColorJitter(brightness=0.2,
                              contrast=0.2,
                              saturation=0.2,
                              hue=0.1,
                              p=0.7),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                A.ToTensorV2(p=1.0)
            ],
            seed=42,
        )
    else:
        transforms = A.Compose(
            [
                A.SmallestMaxSize(
                    max_size=max(cfg.input_size[1], cfg.input_size[2]), p=1.0),
                A.CenterCrop(
                    height=cfg.input_size[1], width=cfg.input_size[2], p=1.0),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                A.ToTensorV2(p=1.0)
            ],
            seed=42,
        )
    
    return transforms