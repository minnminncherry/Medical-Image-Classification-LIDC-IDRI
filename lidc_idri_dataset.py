import os
from torchvision import transforms
import numpy as np
import pydicom
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

# dataset class for LIDC_IDRI
class LIDC_IDRI_Dataset(Dataset):
    i = 0
    def __init__(self,csv_filepath,image_dir,transform=None,id_col="patient_id",label_col="maliganancy",is_test=False,force_rgb=True):
        self.data = pd.read_csv(csv_filepath)
        # Group by patient_id to have one entry per patient with list of labels
        self.grouped = self.data.groupby(id_col)[label_col].apply(list).reset_index()
        self.image_dir = image_dir
        self.transform = transform
        self.id_col = id_col
        self.label_col = label_col
        self.is_test = is_test
        self.force_rgb = force_rgb
   
    def __len__(self):
        return len(self.grouped)

    # Convert DICOM file to PIL Image
    def _dicom_to_pil(self, dicom_path: str) -> Image.Image:
        ds = pydicom.dcmread(dicom_path)
        arr = ds.pixel_array.astype(np.float32)

        # Apply basic rescale if present.
        rescaled_image = (np.maximum(arr, 0) / arr.max()) * 255.0
        final_image = np.uint8(rescaled_image)

        img = Image.fromarray(final_image)

        # Resize to smaller size for memory optimization
        img = img.resize((224, 224), Image.Resampling.LANCZOS)

        # if self.force_rgb:
        #     img = img.convert("RGB")
        return img
    
    # Get item by index, return list of images, patient_id and average malignancy rating for the patient
    def __getitem__(self, idx):
        self.i += 1
        print(f"Processing patient {self.i}/{len(self.grouped)}")
        patient_id = str(self.grouped.iloc[idx][self.id_col]).strip()
        labels = self.grouped.iloc[idx][self.label_col]
        labels = np.mean(labels)  # Median malignancy ratings for the patient

        image_folder = os.path.join(self.image_dir, patient_id)
        if not os.path.exists(image_folder):
            raise FileNotFoundError(
                f"Image folder not found for patient_id={patient_id!r}: {image_folder!r}"
            )

        images = []
        for file in os.listdir(image_folder):
            if file.endswith('.dcm'):
                image_path = os.path.join(image_folder, file)
                img = self._dicom_to_pil(image_path)
                images.append(img)

        if self.transform is not None:
            images = [self.transform(img) for img in images]
        
        if labels <= 2.5:
            self_label = 0  # benign
        elif labels >= 3.5:
            self_label = 1  # malignant
        else:
            self_label = 2  # indeterminate

        return images, patient_id, self_label

# def main():
#     transform = transforms.Compose([
#         transforms.RandomHorizontalFlip(p=0.5),
#         transforms.RandomRotation(10),
#         transforms.ColorJitter(brightness=0.2, contrast=0.2),
#         transforms.ToTensor()])
    
#     dataset = LIDC_IDRI_Dataset(
#         csv_filepath='/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/nodule_data.csv',
#         image_dir='/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/LIDC_IDRI_Label',
#         transform=transform,
#         is_test=False,
#         force_rgb=True)
#     print(f"Dataset length: {len(dataset)}")
#     images, patient_id, labels = dataset[0]
#     print(f"Patient ID: {patient_id}, Labels: {labels}, Number of images: {len(images)}")

# if __name__ == "__main__":
#     main()