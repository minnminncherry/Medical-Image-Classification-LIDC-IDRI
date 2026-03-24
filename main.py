from lidc_idri_dataset import LIDC_IDRI_Dataset
from model import first_data_model
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

if __name__ == "__main__":
    csv_file_path = '/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/nodule_data.csv'
    img_dir = '/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/LIDC_IDRI_Label'

    # Define transformations for data augmentation
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor()])
    
    dataset = LIDC_IDRI_Dataset(csv_file_path, img_dir, transform=transform, is_test=False, force_rgb=False)
    model = first_data_model(dataset)
    train, test = model.define_dataset(dataset)
    train = model.delete_dataset(train, labels_to_delete=[2])
    test = model.delete_dataset(test, labels_to_delete=[2])  
    print(train)
    print(f'train dataset sample : {len(train)} and test dataset sample : {len(test)}')
    train_loader = DataLoader(train, batch_size=16, shuffle=True)
    test_loader = DataLoader(test, batch_size=16, shuffle=False)
    resnet_model = model.define_resnet_model()
    loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(resnet_model.parameters(), lr=1e-4)
    trained_model = model.model_training(train_loader, resnet_model, loss, optimizer, epochs=10, lr=1e-4)
    model.model_eval(test_loader, trained_model,epochs=10, loss=loss, optimizer=optimizer, lr=1e-4)